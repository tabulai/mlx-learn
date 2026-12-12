// Metal GPU batched Random Forest training and flat BFS forest inference on
// Apple Silicon unified memory. Produces bit-for-bit identical CART trees to
// the native CPU engine and scikit-learn.
#include "_forest_builder.h"
#include "_forest_fast_cpu.h"
#include "_forest_shaders.h"
#include "_forest_train_shaders.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cerrno>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>

#ifdef MLX_FOREST_EMBEDDED_LIBRARY
#include "_forest_metallib.h"
#endif

namespace {
using namespace mlx_forest;

const char* const metal_query_capsule = "mlxlearn.forest.metal_query";
constexpr std::uint32_t query_leaf_bit = 0x80000000u;

struct HistTask {
    std::uint32_t sample_offset;
    std::uint32_t count;
    std::uint32_t feature;
    std::uint32_t out_idx;
};
static_assert(sizeof(HistTask) == 16);

struct HistConfig {
    std::uint32_t n_rows;
    std::uint32_t classes;
    std::uint32_t w_bits;
    std::uint32_t w_mask;
    std::uint32_t need_cnt;
    std::uint32_t replicas;
    std::uint32_t num_tasks;
    std::uint32_t pad;
};
static_assert(sizeof(HistConfig) == 32);

struct MetalForestNode {
    std::uint32_t column;
    std::uint32_t child;
    std::uint32_t lo;
    std::uint32_t hi;
};
static_assert(sizeof(MetalForestNode) == 16);

struct Float2 {
    float x, y;
};
static_assert(sizeof(Float2) == 8);

struct ForestQueryParams {
    std::uint32_t rows;
    std::uint32_t cols;
    std::uint32_t n_trees;
    std::uint32_t n_classes;
    std::uint32_t mode;
    std::uint32_t width;
    std::uint32_t checked;
    std::uint32_t align;
};
static_assert(sizeof(ForestQueryParams) == 32);

// ---------------------------------------------------------------------------
// Fork guard & embedded Metal library + binary archive pipeline loader
// ---------------------------------------------------------------------------

std::atomic<pid_t> metal_owner_pid{0};

bool check_metal_process() {
    const pid_t pid = getpid();
    pid_t expected = 0;
    if (!metal_owner_pid.compare_exchange_strong(expected, pid, std::memory_order_relaxed) &&
        expected != pid) {
        PyErr_SetString(PyExc_RuntimeError,
                        "RandomForestClassifier inherited Metal execution after fork. "
                        "Use multiprocessing's 'spawn' start method for this operation.");
        return false;
    }
    return true;
}

id<MTLDevice> forest_metal_device() {
    static id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return dev;
}

void wait_for_forest_command(id<MTLCommandBuffer> cmd, const char* failure) {
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: failure);
}

#ifdef MLX_FOREST_EMBEDDED_LIBRARY
id<MTLLibrary> embedded_forest_library(id<MTLDevice> device) {
    static id<MTLLibrary> embedded = [&]() -> id<MTLLibrary> {
        const std::size_t lib_size = sizeof(forest_metallib) - 1;
        if (lib_size < 4) return nil;
        return [device newLibraryWithData:
            dispatch_data_create(forest_metallib, lib_size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT)
            error:nullptr];
    }();
    return embedded;
}

id<MTLBinaryArchive> shared_forest_archive(id<MTLDevice> device) {
    struct Cache {
        std::mutex mu;
        id<MTLDevice> dev = nil;
        id<MTLBinaryArchive> archive = nil;
        bool attempted = false;
    };
    static auto* cache = new Cache();
    std::lock_guard<std::mutex> lk(cache->mu);
    if (cache->attempted && cache->dev == device) return cache->archive;
    const std::size_t lib_size = sizeof(forest_metallib) - 1;
    id<MTLBinaryArchive> archive = nil;
    if (lib_size >= 4 && std::memcmp(forest_metallib, "MTLB", 4) != 0) {
        if (NSString* tmp_dir = NSTemporaryDirectory()) {
            std::string tmpl(tmp_dir.fileSystemRepresentation);
            if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
            tmpl += "mlx_forest_XXXXXX.metallib";
            const int fd = mkstemps(tmpl.data(), 9);
            if (fd >= 0) {
                std::size_t written = 0;
                while (written < lib_size) {
                    const ssize_t nw = write(fd, forest_metallib + written, lib_size - written);
                    if (nw <= 0) {
                        if (nw < 0 && errno == EINTR) continue;
                        break;
                    }
                    written += std::size_t(nw);
                }
                if (close(fd) == 0 && written == lib_size) {
                    MTLBinaryArchiveDescriptor* desc = [MTLBinaryArchiveDescriptor new];
                    desc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmpl.c_str()]];
                    archive = [device newBinaryArchiveWithDescriptor:desc error:nil];
                }
                unlink(tmpl.c_str());
            }
        }
    }
    cache->dev = device;
    cache->archive = archive;
    cache->attempted = true;
    return archive;
}
#endif

id<MTLComputePipelineState> load_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSString* name) {
    NSError* error = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) throw std::runtime_error("Metal forest kernel absent from library");
    id<MTLComputePipelineState> state = nil;
#ifdef MLX_FOREST_EMBEDDED_LIBRARY
    if (lib == embedded_forest_library(device)) {
        if (id<MTLBinaryArchive> archive = shared_forest_archive(device)) {
            MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            desc.binaryArchives = @[archive];
            state = [device newComputePipelineStateWithDescriptor:desc
                                                          options:MTLPipelineOptionNone
                                                       reflection:nil
                                                            error:nil];
        }
    }
#endif
    if (!state) state = [device newComputePipelineStateWithFunction:fn error:&error];
    if (!state) throw std::runtime_error(error.localizedDescription.UTF8String ?: "Metal forest pipeline failed");
    return state;
}

struct TrainBufPool {
    id<MTLBuffer> qcol_buf = nil;
    id<MTLBuffer> qrow_buf = nil;
    id<MTLBuffer> fk_buf = nil;
    id<MTLBuffer> v2b_buf = nil;
    id<MTLBuffer> bmin_buf = nil;
    id<MTLBuffer> nnz_buf = nil;
    id<MTLBuffer> nonu8_buf = nil;
    id<MTLBuffer> b0_buf = nil;
    id<MTLBuffer> b1_buf = nil;
    id<MTLBuffer> meta_buf = nil;
    id<MTLBuffer> stk_buf = nil;
    id<MTLBuffer> ord_buf = nil;
    id<MTLBuffer> node_buf = nil;
    id<MTLBuffer> cnt_buf = nil;
    RawVector<std::uint32_t> csc_data;
    std::vector<BuiltTree> trees;
    std::vector<std::uint8_t> vs_vec;
    std::vector<int> csc_nnz;
    std::vector<std::size_t> csc_off;
};

struct ForestEngine {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> hist_single = nil;
    id<MTLComputePipelineState> hist_tiled = nil;
    id<MTLComputePipelineState> query_f32 = nil;
    id<MTLComputePipelineState> query_f64 = nil;
    id<MTLComputePipelineState> ds_scan_u8 = nil;
    id<MTLComputePipelineState> ds_quantize_u8 = nil;
    id<MTLComputePipelineState> persistent_tree = nil;
    std::mutex train_buf_mu;
    TrainBufPool shared_pool;

    explicit ForestEngine(id<MTLDevice> dev) : device(dev) {
        queue = [device newCommandQueue];
        if (!queue) throw std::runtime_error("Metal forest command queue unavailable");
        id<MTLLibrary> lib = nil;
        id<MTLLibrary> train_lib = nil;
#ifdef MLX_FOREST_EMBEDDED_LIBRARY
        lib = embedded_forest_library(device);
        train_lib = lib;
#endif
        if (!lib) {
            NSError* err = nil;
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.fastMathEnabled = NO;
            lib = [device newLibraryWithSource:[NSString stringWithUTF8String:forest_metal_msl]
                                       options:opts error:&err];
            if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String ?: "Metal forest library failed");

            MTLCompileOptions* top = [MTLCompileOptions new];
            top.languageVersion = MTLLanguageVersion2_3;
            top.fastMathEnabled = YES;
            train_lib = [device newLibraryWithSource:[NSString stringWithUTF8String:forest_train_metal_msl]
                                             options:top error:&err];
            if (!train_lib) throw std::runtime_error(err.localizedDescription.UTF8String ?: "Metal forest train library failed");
        }
        hist_single = load_pipeline(device, lib, @"forest_hist_single");
        hist_tiled = load_pipeline(device, lib, @"forest_hist_tiled");
        query_f32 = load_pipeline(device, lib, @"forest_query_f32");
        query_f64 = load_pipeline(device, lib, @"forest_query_f64");
        ds_scan_u8 = load_pipeline(device, train_lib, @"ds_scan_u8");
        ds_quantize_u8 = load_pipeline(device, train_lib, @"ds_quantize_u8");
        persistent_tree = load_pipeline(device, train_lib, @"persistent_rf_handoff");
    }
};

std::atomic<bool> engine_ready{false};
std::atomic<ForestEngine*> engine_ptr{nullptr};

using EngineFuture = std::shared_future<ForestEngine*>;
struct ReleaseFuture {
    pid_t owner = 0;
    void operator()(EngineFuture* f) const {
        if (getpid() == owner) delete f;
    }
};

const EngineFuture& prepare_engine_async() {
    const pid_t owner = getpid();
    static const std::unique_ptr<EngineFuture, ReleaseFuture> future{
        new EngineFuture(std::async(std::launch::async, []() -> ForestEngine* {
            @autoreleasepool {
                id<MTLDevice> dev = forest_metal_device();
                if (!dev) return nullptr;
                static auto* eng = new ForestEngine(dev);
                engine_ptr.store(eng, std::memory_order_release);
                engine_ready.store(true, std::memory_order_release);
                return eng;
            }
        }).share()),
        ReleaseFuture{owner}};
    return *future;
}

ForestEngine* get_engine() {
    if (auto* p = engine_ptr.load(std::memory_order_acquire)) return p;
    return prepare_engine_async().get();
}

id<MTLBuffer> borrow_buffer(id<MTLDevice> dev, const void* ptr, std::size_t size, NSUInteger& offset) {
    const std::size_t page = std::size_t(getpagesize());
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    offset = NSUInteger(addr % page);
    const std::size_t length = (size + offset + page - 1u) / page * page;
    id<MTLBuffer> b = nil;
    if (length <= dev.maxBufferLength) {
        b = [dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(addr - offset)
                                   length:length
                                  options:MTLResourceStorageModeShared
                              deallocator:nil];
    }
    if (!b) {
        offset = 0;
        if (size > dev.maxBufferLength) throw std::bad_alloc();
        b = [dev newBufferWithBytes:ptr length:size options:MTLResourceStorageModeShared];
    }
    if (!b) throw std::bad_alloc();
    return b;
}

// Reusable shared buffer grower to minimize page faults across lockstep GPU rounds.
void ensure_mtl_buffer(id<MTLDevice> dev, id<MTLBuffer> __strong& buf, std::size_t needed) {
    if (needed == 0) needed = 64;
    if (buf && std::size_t(buf.length) >= needed) return;
    const std::size_t alloc = std::max<std::size_t>(needed, 4096u);
    buf = [dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
    if (!buf) throw std::bad_alloc();
}

// ---------------------------------------------------------------------------
// Lockstep DFS-Coalesced Multi-Tree Metal Training
// ---------------------------------------------------------------------------

struct ActiveTreeState {
    int tree_idx = 0;
    std::uint32_t sample_base = 0;  // base offset within bank 0 (and bank 1)
    int n_active = 0;
    std::int64_t root_w = 0;
    double min_weight_leaf = 0.;
    unsigned seed = 0;
    std::vector<int> order;
    std::vector<int> constants;
    std::vector<IntTreeWorkspace::Frame> stack;

    // Speculative features drawn for the current lockstep GPU round.
    struct SpecFeat {
        int feature;
        int out_idx;
    };
    std::vector<SpecFeat> spec_feats;
};

// Advance one tree's DFS stack on CPU until either stack is empty OR top node is large
// enough for GPU histogram coalescing.
void advance_small_nodes_cpu(ActiveTreeState& st, const ForestDataset& ds,
                             TreeSample* bank0, TreeSample* bank1,
                             const ForestParams& params, int classes,
                             unsigned w_bits, std::uint32_t w_mask,
                             int gpu_min_size, IntTreeWorkspace& ws, BuiltTree& out) {
    const int d = ds.features;
    const int k = classes;
    const bool use_bin = ds.use_binning;
    const int min_leaf = params.min_leaf;
    const int min_split = params.min_split;
    const int max_depth = params.max_depth;
    const int max_features = params.max_features;
    const double min_decrease = params.min_decrease;
    const double min_weight_leaf = st.min_weight_leaf;
    const double root_w_d = double(st.root_w);
    const bool need_cnt = (min_leaf > 1);
    const int direct_limit = (k <= 4) ? 192 : ((k <= 8) ? 256 : 384);
    const std::size_t hist_stride = 256u * std::size_t(k);

    while (!st.stack.empty()) {
        auto& top = st.stack.back();
        const double impurity = gini_i64(top.squares, top.total_w);
        const bool is_leaf = (top.depth >= max_depth || top.size < min_split ||
                              top.size < 2 * min_leaf || impurity <= eps ||
                              double(top.total_w) < 2. * min_weight_leaf);
        if (!is_leaf && top.size >= gpu_min_size) {
            return;  // Ready for coalesced Metal GPU round!
        }

        IntTreeWorkspace::Frame t = std::move(st.stack.back());
        st.stack.pop_back();

        const int node_id = int(out.nodes.size());
        if (t.parent >= 0) {
            (t.left_child ? out.nodes[std::size_t(t.parent)].left
                          : out.nodes[std::size_t(t.parent)].right) = node_id;
        }
        if (t.depth > out.depth) out.depth = t.depth;
        out.nodes.push_back({-1, -1, -2, t.size, -2., impurity});
        for (int c = 0; c < k; ++c) out.counts_i32.push_back(Index(t.cw[c]));
        if (is_leaf) continue;

        const TreeSample* src = ((t.depth & 1) ? bank1 : bank0) + st.sample_base + t.begin;
        IntBestSplit best;
        const int known = t.known_constants;
        int f_i = d, f_j = known, n_drawn = 0, n_visited = 0, n_sampled = 0;
        const bool use_hist_stage = use_bin && (t.size >= direct_limit);

        if (!use_hist_stage) {
            while (f_i > f_j && (n_visited < max_features || n_sampled == 0)) {
                ++n_visited;
                if (st.seed == 0u) st.seed = 1u;
                st.seed ^= st.seed << 13;
                st.seed ^= st.seed >> 17;
                st.seed ^= st.seed << 5;
                int j = n_drawn + int((st.seed & 0x7fffffffu) % std::uint32_t(f_i - f_j + known - n_drawn));
                if (j < known) {
                    std::swap(st.order[std::size_t(n_drawn++)], st.order[std::size_t(j)]);
                    continue;
                }
                j += f_j - known;
                const int f = st.order[std::size_t(j)];
                const FeatKind fk = ds.kind[std::size_t(f)];
                if (fk == FeatKind::Constant) {
                    std::swap(st.order[std::size_t(f_j++)], st.order[std::size_t(j)]);
                    continue;
                }
                bool non_const;
                if (use_bin && fk == FeatKind::Binary) {
                    non_const = eval_binary_int(ds, f, n_sampled, src, t.size, k, w_bits, w_mask,
                                                t.total_w, t.cw.data(), min_leaf, min_weight_leaf, best);
                } else if (use_bin && fk == FeatKind::ExactBinned &&
                           ds.n_bins[std::size_t(f)] <= std::min(64, t.size / 2)) {
                    const int nb = ds.n_bins[std::size_t(f)];
                    build_int_histogram(ds, f, src, t.size, nb, k, w_bits, w_mask, need_cnt,
                                        ws.scratch_w.data(), ws.scratch_cnt.data());
                    non_const = scan_int_histogram_boundaries(
                        ds, f, t.size, k, t.total_w, t.cw.data(),
                        ws.scratch_w.data(), ws.scratch_cnt.data(), need_cnt,
                        min_leaf, min_weight_leaf, n_sampled, best) != -1;
                } else {
                    non_const = eval_direct_int(ds, f, n_sampled, src, t.size, k, w_bits, w_mask,
                                                t.total_w, t.cw.data(), min_leaf, min_weight_leaf,
                                                ws, best);
                }
                if (!non_const) {
                    std::swap(st.order[std::size_t(f_j++)], st.order[std::size_t(j)]);
                    continue;
                }
                ++n_sampled;
                std::swap(st.order[std::size_t(--f_i)], st.order[std::size_t(j)]);
            }
        } else {
            ws.cand_feats.clear();
            ws.cand_order_idx.clear();
            ws.cand_mode.clear();
            while (f_i > f_j && (n_visited < max_features || n_sampled == 0)) {
                ++n_visited;
                if (st.seed == 0u) st.seed = 1u;
                st.seed ^= st.seed << 13;
                st.seed ^= st.seed >> 17;
                st.seed ^= st.seed << 5;
                int j = n_drawn + int((st.seed & 0x7fffffffu) % std::uint32_t(f_i - f_j + known - n_drawn));
                if (j < known) {
                    std::swap(st.order[std::size_t(n_drawn++)], st.order[std::size_t(j)]);
                    continue;
                }
                j += f_j - known;
                const int f = st.order[std::size_t(j)];
                const FeatKind fk = ds.kind[std::size_t(f)];
                if (fk == FeatKind::Constant) {
                    std::swap(st.order[std::size_t(f_j++)], st.order[std::size_t(j)]);
                    continue;
                }
                if (fk == FeatKind::Binary) {
                    if (!eval_binary_int(ds, f, n_sampled, src, t.size, k, w_bits, w_mask,
                                         t.total_w, t.cw.data(), min_leaf, min_weight_leaf, best)) {
                        std::swap(st.order[std::size_t(f_j++)], st.order[std::size_t(j)]);
                        continue;
                    }
                    ++n_sampled;
                    std::swap(st.order[std::size_t(--f_i)], st.order[std::size_t(j)]);
                    continue;
                }
                const int nb = ds.n_bins[std::size_t(f)];
                const int slot = int(ws.cand_feats.size());
                std::uint32_t* hw;
                std::uint32_t* hcnt;
                if (fk == FeatKind::QuantileBinned) {
                    if (ws.cand_hists.size() < std::size_t(slot + 1) * hist_stride) {
                        ws.cand_hists.resize(std::size_t(slot + 1) * hist_stride);
                        ws.cand_cnts.resize(std::size_t(slot + 1) * 256u);
                    }
                    hw = ws.cand_hists.data() + std::size_t(slot) * hist_stride;
                    hcnt = ws.cand_cnts.data() + std::size_t(slot) * 256u;
                } else {
                    hw = ws.scratch_w.data();
                    hcnt = ws.scratch_cnt.data();
                }
                build_int_histogram(ds, f, src, t.size, nb, k, w_bits, w_mask, need_cnt, hw, hcnt);
                const int status = scan_int_histogram_boundaries(
                    ds, f, t.size, k, t.total_w, t.cw.data(), hw, hcnt, need_cnt,
                    min_leaf, min_weight_leaf, n_sampled, best);
                if (status == -1) {
                    std::swap(st.order[std::size_t(f_j++)], st.order[std::size_t(j)]);
                    continue;
                }
                if (status == 0) {
                    const float* __restrict cx = ds.col_x(f);
                    float lo = cx[src[0].row], hi = lo;
                    for (int i = 1; i < t.size; ++i) {
                        const float v = cx[src[i].row];
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                    if (hi <= lo + feature_tolerance) {
                        std::swap(st.order[std::size_t(f_j++)], st.order[std::size_t(j)]);
                        continue;
                    }
                    ws.cand_feats.push_back(f);
                    ws.cand_order_idx.push_back(n_sampled);
                    ws.cand_mode.push_back(1);
                    ++n_sampled;
                    std::swap(st.order[std::size_t(--f_i)], st.order[std::size_t(j)]);
                    continue;
                }
                if (fk == FeatKind::QuantileBinned) {
                    ws.cand_feats.push_back(f);
                    ws.cand_order_idx.push_back(n_sampled);
                    ws.cand_mode.push_back(0);
                }
                ++n_sampled;
                std::swap(st.order[std::size_t(--f_i)], st.order[std::size_t(j)]);
            }
            for (int ci = 0; ci < int(ws.cand_feats.size()); ++ci) {
                const int f = ws.cand_feats[std::size_t(ci)];
                const int oidx = ws.cand_order_idx[std::size_t(ci)];
                if (ws.cand_mode[std::size_t(ci)] == 1) {
                    eval_direct_int(ds, f, oidx, src, t.size, k, w_bits, w_mask,
                                    t.total_w, t.cw.data(), min_leaf, min_weight_leaf, ws, best);
                } else {
                    const std::uint32_t* hw = ws.cand_hists.data() + std::size_t(ci) * hist_stride;
                    const std::uint32_t* hcnt = ws.cand_cnts.data() + std::size_t(ci) * 256u;
                    refine_int_quantile_feature(ds, f, oidx, src, t.size, k, w_bits, w_mask,
                                                t.total_w, t.cw.data(), hw, hcnt, need_cnt,
                                                min_leaf, min_weight_leaf, ws, best);
                }
            }
        }

        std::copy_n(st.constants.begin(), known, st.order.begin());
        std::copy(st.order.begin() + known, st.order.begin() + f_j, st.constants.begin() + known);
        const int new_known = f_j;

        if (best.feature < 0) continue;
        const double tw_d = double(t.total_w);
        const double gain = (tw_d / root_w_d) * std::fma(
            -double(best.left_w) / tw_d, best.left_gini,
            std::fma(-double(best.right_w) / tw_d, best.right_gini, impurity));
        if (gain + eps < min_decrease) continue;

        TreeSample* dst = ((t.depth & 1) ? bank0 : bank1) + st.sample_base + t.begin;
        if (int(ws.part_right.size()) < t.size) ws.part_right.resize(std::size_t(t.size));
        int left_n = 0;
        SmallCw lcw, rcw;
        double threshold = 0.;
        partition_samples_int(ds, best, src, t.size, dst, ws.part_right.data(),
                              k, w_bits, w_mask, t.cw.data(),
                              left_n, lcw, rcw, threshold);
        const int right_n = t.size - left_n;

        out.nodes[std::size_t(node_id)].feature = best.feature;
        out.nodes[std::size_t(node_id)].threshold = threshold;

        std::int64_t lsq = 0, rsq = 0;
        for (int c = 0; c < k; ++c) {
            lsq += lcw[c] * lcw[c];
            rsq += rcw[c] * rcw[c];
        }
        st.stack.push_back({t.begin + left_n, right_n, t.depth + 1, new_known,
                            node_id, false, best.right_w, rsq, std::move(rcw)});
        st.stack.push_back({t.begin, left_n, t.depth + 1, new_known,
                            node_id, true, best.left_w, lsq, std::move(lcw)});
    }
}

PyObject* ready(PyObject*, PyObject*) {
    if (engine_ready.load(std::memory_order_acquire)) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

PyObject* prepare(PyObject*, PyObject*) {
    if (!check_metal_process()) return nullptr;
    @autoreleasepool {
        if (!forest_metal_device()) Py_RETURN_FALSE;
        prepare_engine_async();
    }
    Py_RETURN_TRUE;
}

PyObject* fit_forest(PyObject*, PyObject* args) {
    if (!check_metal_process()) return nullptr;
    PyObject *x_obj, *y_obj, *seeds_obj, *sw_obj;
    int classes, n_estimators, max_depth, min_split, min_leaf, max_features;
    double min_weight_fraction_leaf, min_decrease;
    int bootstrap, n_samples_bootstrap, balanced_subsample, n_threads;
    int gpu_mode = 0;  // 0 = pure GPU (device="gpu"), 1 = hybrid multi-wave GPU+CPU (device="auto")
    int draw_by_weight = 1;  // 0: sklearn < 1.9 bootstrap weighting

    if (!PyArg_ParseTuple(args, "OOiiiiiiddpiOOpi|ip",
                          &x_obj, &y_obj, &classes, &n_estimators,
                          &max_depth, &min_split, &min_leaf, &max_features,
                          &min_weight_fraction_leaf, &min_decrease,
                          &bootstrap, &n_samples_bootstrap,
                          &seeds_obj, &sw_obj, &balanced_subsample, &n_threads, &gpu_mode,
                          &draw_by_weight)) {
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
    if (has_sw && !get_buffer(sw_obj, sw, false, "sample_weight", DType::f64, 1)) return nullptr;

    const int n = int(x.dim(0));
    const int d = int(x.dim(1));
    if (n <= 0 || x.dim(0) > INT_MAX || d <= 0 || x.dim(1) > INT_MAX ||
        y.dim(0) != x.dim(0) || classes < 1 || classes > 16 || classes > n ||
        n_estimators < 1 || int(seeds.dim(0)) != n_estimators ||
        max_depth < 0 || min_split < 2 || min_leaf < 1 ||
        max_features < 1 || max_features > d ||
        !(min_weight_fraction_leaf >= 0. && min_weight_fraction_leaf <= 0.5) ||
        !(min_decrease >= 0.) ||
        (has_sw && sw.dim(0) != x.dim(0)) ||
        (bootstrap && n_samples_bootstrap < 1)) {
        PyErr_SetString(PyExc_ValueError, "invalid Metal random forest parameters");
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

    std::vector<BuiltTree> local_trees;
    std::exception_ptr error;
    bool no_device = false;
    bool auto_fallback_cpu = false;
    bool used_shared_trees = false;
    std::unique_lock<std::mutex> shared_buf_lk;
    TrainBufPool local_pool;
    TrainBufPool* active_bp = nullptr;

    Py_BEGIN_ALLOW_THREADS
    @autoreleasepool {
        try {
            // Overlap Metal pipeline startup with lightweight validation & weight prep.
            const auto& eng_fut = prepare_engine_async();

            const float* x_ptr = x.data<const float>();
            const Index* y_ptr = y.data<const Index>();
            for (int i = 0; i < n; ++i) {
                if (y_ptr[i] < 0 || y_ptr[i] >= classes) throw InputError("invalid class index");
            }

            std::vector<double> cdf;
            double sw_sum = 0.;
            bool sw_uniform = true;
            double sw_const = 1.;
            BootstrapWeights bw;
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
            }
            bw.plan(bootstrap != 0, has_sw ? sw.data<const double>() : nullptr, n, n_samples_bootstrap,
                    draw_by_weight != 0);
            // The caller routes float64 tree weights to the CPU engines.
            if (!bw.integer())
                throw InputError("Metal forest training requires integer bootstrap weights or uniform positive weights.");
            if (bw.weighted_draw) {
                const double* sw_ptr = sw.data<const double>();
                cdf.resize(std::size_t(n));
                double acc = 0.;
                for (int i = 0; i < n; ++i) {
                    acc += sw_ptr[i] / sw_sum;
                    cdf[std::size_t(i)] = acc;
                }
                const double last = cdf[std::size_t(n - 1)];
                if (last > 0.) for (double& v : cdf) v /= last;
            }
            const std::int32_t* mult_ptr = bw.mult_ptr();
            // Integer trees whose counts are scaled by the one sample weight at the end.
            const bool scale_counts = has_sw && sw_const != 1. && (!bootstrap || bw.scale_counts());

            ForestEngine* eng = eng_fut.get();
            if (!eng) {
                no_device = true;
            } else {
                // Fast persistent GPU / exact multi-wave GPU->CPU DFS handoff path
                // for uint8-valued float32 datasets (e.g., MNIST/image/quantized).
                const std::uint32_t hist_words = 256u * ((std::uint32_t(classes) + 1u) >> 1u);
                const std::uint32_t d_u32 = (std::uint32_t(d) + 1u) >> 1u;
                const std::uint32_t dyn_tg_bytes =
                    ((hist_words + d_u32 + ((std::uint32_t(d) + 3u) >> 2u)) * 4u + 15u) & ~15u;
                const std::size_t total_tg_bytes =
                    std::size_t(dyn_tg_bytes) + std::size_t(eng->persistent_tree.staticThreadgroupMemoryLength);
                const std::uint64_t total_samples_est = std::uint64_t(n_estimators) * std::uint64_t(n);
                const bool fast_params_ok =
                    (n >= 64 && n <= 65535 && d <= 2048 &&
                     classes >= 2 && classes <= (gpu_mode == 1 ? 12 : 16) &&
                     min_leaf == 1 && min_weight_fraction_leaf == 0. && min_decrease == 0. &&
                     (!bootstrap || bw.total_bound <= 65535) &&
                     (bootstrap || (sw_uniform && sw_const > 0.)) &&
                     !(bootstrap && balanced_subsample != 0) &&
                     total_tg_bytes <= 32768u &&
                     total_samples_est <= 32000000ULL &&
                     total_samples_est * sizeof(CompactSample) <= std::size_t(eng->device.maxBufferLength) &&
                     precheck_u8_sample(x_ptr, std::size_t(n) * std::size_t(d)));

                bool used_fast_persistent = false;
                if (fast_params_ok) {
                    struct DsCfgHost { std::uint32_t n, d; };
                    struct ForestGpuCfgHost {
                        std::uint32_t n, d, k, md, ms, ml, mf, wb, wm, nt, qrm, hw, wbgt, toff, sm_w, p1;
                    };
                    static_assert(sizeof(ForestGpuCfgHost) == 64);

                    // Reuse persistent Metal + CPU scratch buffers when uncontended (zero page faults).
                    shared_buf_lk = std::unique_lock<std::mutex>(eng->train_buf_mu, std::try_to_lock);
                    active_bp = shared_buf_lk.owns_lock() ? &eng->shared_pool : &local_pool;
                    TrainBufPool& bp = *active_bp;
                    if (int(bp.trees.size()) < n_estimators) bp.trees.resize(static_cast<std::size_t>(n_estimators));
                    auto& out_trees = bp.trees;

                    const std::size_t nd = std::size_t(n) * std::size_t(d);
                    const std::uint32_t ncap = (max_depth <= 10)
                        ? std::min<std::uint32_t>(16384u, std::max<std::uint32_t>(512u, (1u << (max_depth + 1)) + 64u))
                        : (gpu_mode == 1 ? 8192u : 16384u);

                    ensure_mtl_buffer(eng->device, bp.qcol_buf, nd);
                    ensure_mtl_buffer(eng->device, bp.qrow_buf, nd);
                    ensure_mtl_buffer(eng->device, bp.fk_buf, std::size_t(d));
                    ensure_mtl_buffer(eng->device, bp.v2b_buf, std::size_t(d) * 256u);
                    ensure_mtl_buffer(eng->device, bp.bmin_buf, std::size_t(d) * 256u * sizeof(float));
                    ensure_mtl_buffer(eng->device, bp.nnz_buf, std::size_t(d) * sizeof(std::uint32_t));
                    ensure_mtl_buffer(eng->device, bp.nonu8_buf, 16u);
                    ensure_mtl_buffer(eng->device, bp.b0_buf, std::size_t(total_samples_est) * sizeof(CompactSample));
                    ensure_mtl_buffer(eng->device, bp.b1_buf, std::size_t(total_samples_est) * sizeof(CompactSample));
                    ensure_mtl_buffer(eng->device, bp.meta_buf, std::size_t(n_estimators) * sizeof(GpuTreeMetaHost));
                    ensure_mtl_buffer(eng->device, bp.stk_buf, std::size_t(n_estimators) * 64u * sizeof(FrameGpuHost));
                    ensure_mtl_buffer(eng->device, bp.ord_buf, std::size_t(n_estimators) * std::size_t(d) * sizeof(std::uint16_t));
                    ensure_mtl_buffer(eng->device, bp.node_buf, std::size_t(n_estimators) * std::size_t(ncap) * sizeof(GpuNodeHost));
                    ensure_mtl_buffer(eng->device, bp.cnt_buf, std::size_t(n_estimators) * std::size_t(ncap) * std::size_t(classes) * sizeof(std::uint32_t));

                    // Fused Stage 1: GPU ds_scan_u8 + ds_quantize_u8 overlapped with CPU bootstrap+pack!
                    NSUInteger x_offset = 0;
                    id<MTLBuffer> x_buf = borrow_buffer(eng->device, x_ptr, nd * sizeof(float), x_offset);
                    *static_cast<std::uint32_t*>(bp.nonu8_buf.contents) = 0u;
                    DsCfgHost dcfg{std::uint32_t(n), std::uint32_t(d)};
                    id<MTLCommandBuffer> cb_ds = [eng->queue commandBuffer];
                    id<MTLComputeCommandEncoder> e1 = [cb_ds computeCommandEncoder];
                    if (!e1) throw std::runtime_error("could not encode Metal forest dataset scan");
                    [e1 setComputePipelineState:eng->ds_scan_u8];
                    [e1 setBuffer:x_buf offset:x_offset atIndex:0];
                    [e1 setBuffer:bp.fk_buf offset:0 atIndex:1];
                    [e1 setBuffer:bp.v2b_buf offset:0 atIndex:2];
                    [e1 setBuffer:bp.bmin_buf offset:0 atIndex:3];
                    [e1 setBuffer:bp.nnz_buf offset:0 atIndex:4];
                    [e1 setBuffer:bp.nonu8_buf offset:0 atIndex:5];
                    [e1 setBytes:&dcfg length:sizeof(dcfg) atIndex:6];
                    [e1 dispatchThreadgroups:MTLSizeMake(std::size_t(d), 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e1 endEncoding];

                    id<MTLComputeCommandEncoder> e2 = [cb_ds computeCommandEncoder];
                    if (!e2) throw std::runtime_error("could not encode Metal forest quantization");
                    [e2 setComputePipelineState:eng->ds_quantize_u8];
                    [e2 setBuffer:x_buf offset:x_offset atIndex:0];
                    [e2 setBuffer:bp.v2b_buf offset:0 atIndex:1];
                    [e2 setBuffer:bp.qcol_buf offset:0 atIndex:2];
                    [e2 setBuffer:bp.qrow_buf offset:0 atIndex:3];
                    [e2 setBytes:&dcfg length:sizeof(dcfg) atIndex:4];
                    [e2 dispatchThreadgroups:MTLSizeMake((std::size_t(d) + 31u) / 32u,
                                                         (std::size_t(n) + 31u) / 32u, 1)
                       threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
                    [e2 endEncoding];
                    [cb_ds commit];

                    const std::int32_t* seed_ptr = seeds.data<const std::int32_t>();
                    const double* cdf_ptr = cdf.empty() ? nullptr : cdf.data();
                    auto* b0_p = static_cast<CompactSample*>(bp.b0_buf.contents);
                    auto* b1_p = static_cast<CompactSample*>(bp.b1_buf.contents);
                    auto* mp = static_cast<GpuTreeMetaHost*>(bp.meta_buf.contents);
                    auto* sp_gpu = static_cast<FrameGpuHost*>(bp.stk_buf.contents);

                    std::atomic<std::int32_t> global_max_w{1};
                    parallel_for(std::size_t(n_estimators), std::min(workers, n_estimators),
                                 double(n_estimators) * double(n) * 4., [&](std::size_t ti) {
                        thread_local std::vector<std::int32_t> boot_cnt;
                        const std::uint32_t tseed = std::uint32_t(seed_ptr[ti]);
                        const std::uint32_t base_pos = std::uint32_t(ti) * std::uint32_t(n);
                        std::uint32_t pos = base_pos;
                        std::int32_t mw = 1;
                        FrameGpuHost fr{};
                        fr.par = -1;
                        if (bootstrap) {
                            if (int(boot_cnt.size()) < n) boot_cnt.resize(std::size_t(n));
                            std::int32_t* cp = boot_cnt.data();
                            generate_bootstrap_counts(tseed, n, n_samples_bootstrap, cdf_ptr, cp, mult_ptr);
                            for (int r = 0; r < n; ++r) {
                                const std::int32_t w = cp[r];
                                if (w > 0) {
                                    if (w > mw) mw = w;
                                    const std::uint32_t c = std::uint32_t(y_ptr[r]);
                                    b0_p[pos++] = pack_compact_sample(std::uint32_t(r), c, std::uint32_t(w));
                                    fr.cw[c] += std::uint32_t(w);
                                    fr.tw += std::uint32_t(w);
                                }
                            }
                        } else {
                            for (int r = 0; r < n; ++r) {
                                const std::uint32_t c = std::uint32_t(y_ptr[r]);
                                b0_p[pos++] = pack_compact_sample(std::uint32_t(r), c, 1u);
                                fr.cw[c] += 1u;
                            }
                            fr.tw = std::uint32_t(n);
                        }
                        fr.sz = pos - base_pos;
                        mp[ti] = {
                            base_pos, fr.sz, derive_splitter_seed(tseed), fr.tw,
                            ncap, std::uint32_t(ti) * ncap, 0u, 0u, 0u, 0u, 0u, 0u
                        };
                        sp_gpu[ti * 64u] = fr;
                        std::int32_t cur = global_max_w.load(std::memory_order_relaxed);
                        while (mw > cur && !global_max_w.compare_exchange_weak(cur, mw, std::memory_order_relaxed)) {}
                    });

                    wait_for_forest_command(cb_ds, "Metal forest dataset quantization failed");
                    const std::uint32_t nonu8 = *static_cast<const std::uint32_t*>(bp.nonu8_buf.contents);
                    const std::int32_t max_w = global_max_w.load(std::memory_order_relaxed);

                    if (nonu8 == 0u && max_w <= 255) {
                        const unsigned wb = (max_w <= 15) ? 4u : 8u;
                        const std::uint32_t wm = (1u << wb) - 1u;

                        FastModTable fm;
                        fm.init(d + 16);

                        if (gpu_mode == 0) {
                            // Pure GPU persistent path (device="gpu"): dispatch in chunks of <= 64 TGs
                            // so every Apple Silicon GPU stays within <= 2 TGs/core resident occupancy.
                            const int gpu_chunk = 64;
                            for (int g_off = 0; g_off < n_estimators; g_off += gpu_chunk) {
                                const int g_cnt = std::min(gpu_chunk, n_estimators - g_off);
                                ForestGpuCfgHost cfgw{
                                    std::uint32_t(n), std::uint32_t(d), std::uint32_t(classes),
                                    std::uint32_t(max_depth), std::uint32_t(min_split), std::uint32_t(min_leaf),
                                    std::uint32_t(max_features), wb, wm, std::uint32_t(g_cnt),
                                    256u, hist_words, 0u, std::uint32_t(g_off), 25u, 0u
                                };
                                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                if (!enc) throw std::runtime_error("could not encode Metal forest training");
                                [enc setComputePipelineState:eng->persistent_tree];
                                [enc setBuffer:bp.qcol_buf offset:0 atIndex:0];
                                [enc setBuffer:bp.qrow_buf offset:0 atIndex:1];
                                [enc setBuffer:bp.fk_buf offset:0 atIndex:2];
                                [enc setBuffer:bp.bmin_buf offset:0 atIndex:3];
                                [enc setBuffer:bp.b0_buf offset:0 atIndex:4];
                                [enc setBuffer:bp.b1_buf offset:0 atIndex:5];
                                [enc setBuffer:bp.meta_buf offset:0 atIndex:6];
                                [enc setBuffer:bp.stk_buf offset:0 atIndex:7];
                                [enc setBuffer:bp.node_buf offset:0 atIndex:8];
                                [enc setBuffer:bp.cnt_buf offset:0 atIndex:9];
                                [enc setBuffer:bp.ord_buf offset:0 atIndex:10];
                                [enc setBytes:&cfgw length:sizeof(cfgw) atIndex:11];
                                [enc setThreadgroupMemoryLength:dyn_tg_bytes atIndex:0];
                                [enc dispatchThreadgroups:MTLSizeMake(std::size_t(g_cnt), 1, 1)
                                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [enc endEncoding];
                                [cb commit];
                                wait_for_forest_command(cb, "Metal forest training failed");
                            }

                            std::vector<std::uint8_t> vs_vec(std::size_t(d), 0u);
                            const auto* nnz_p = static_cast<const std::uint32_t*>(bp.nnz_buf.contents);
                            for (int f = 0; f < d; ++f) {
                                vs_vec[std::size_t(f)] = (nnz_p[f] * 5u <= std::uint32_t(n)) ? 1u : 0u;
                            }
                            FastDsView ds_v;
                            ds_v.rows = n; ds_v.features = d; ds_v.classes = classes;
                            ds_v.qcol = static_cast<const std::uint8_t*>(bp.qcol_buf.contents);
                            ds_v.qrow = static_cast<const std::uint8_t*>(bp.qrow_buf.contents);
                            ds_v.bmin = static_cast<const float*>(bp.bmin_buf.contents);
                            ds_v.kind = static_cast<const std::uint8_t*>(bp.fk_buf.contents);
                            ds_v.very_sparse = vs_vec.data();
                            ds_v.has_csc = false;

                            const auto* gn_all = static_cast<const GpuNodeHost*>(bp.node_buf.contents);
                            const auto* gc_all = static_cast<const std::uint32_t*>(bp.cnt_buf.contents);
                            const auto* ord_all = static_cast<const std::uint16_t*>(bp.ord_buf.contents);

                            parallel_for(std::size_t(n_estimators), std::min(workers, n_estimators),
                                         double(n_estimators) * 2000., [&](std::size_t ti) {
                                thread_local FastCpuWS cws;
                                unpack_and_resume_gpu_tree(
                                    int(ti), ds_v, fm, base_params, wb, wm, int(max_w),
                                    mp[ti], gn_all, gc_all, sp_gpu, ord_all, b0_p, b1_p, cws, out_trees[ti]);
                            });
                        } else {
                            // Hybrid multi-wave exact GPU->CPU DFS handoff (device="auto"):
                            // Launch Wave 1 immediately while CPU builds sparse CSC + steals full trees!
                            const int eff_d = std::min(max_depth, 30);
                            const double n_scale = double(n) / 60000.0;
                            int w1_sz = 40, w2_sz = 40, max_waves = 2, min_wave = 12;
                            int b1 = 25000, b_next = 45000, sm_w = 25, gpu_res = 0;
                            if (eff_d <= 9) {
                                w1_sz = std::max(1, std::min(n_estimators, (n_estimators * 54 + 50) / 100));
                                w2_sz = w1_sz;
                                max_waves = 1;
                                b1 = (eff_d <= 6) ? 0 : std::max(4000, int(25000.0 * n_scale));
                                b_next = b1;
                                sm_w = 25;
                            } else if (eff_d <= 14) {
                                w1_sz = std::min(n_estimators, 40);
                                w2_sz = std::min(n_estimators, 52);
                                max_waves = (n_estimators >= 32) ? 2 : 1;
                                min_wave = std::min(12, std::max(4, n_estimators / 8));
                                b1 = std::max(4000, int(16000.0 * n_scale));
                                b_next = std::max(5000, int(32000.0 * n_scale));
                                sm_w = 25;
                            } else {
                                w1_sz = std::min(n_estimators, 40);
                                w2_sz = std::min(n_estimators, 40);
                                max_waves = (n_estimators >= 32) ? 2 : 1;
                                min_wave = std::min(12, std::max(4, n_estimators / 8));
                                b1 = std::max(5000, int(25000.0 * n_scale));
                                b_next = std::max(6000, int(45000.0 * n_scale));
                                sm_w = 25;
                                gpu_res = (n_estimators >= 96) ? std::min(w1_sz + w2_sz, (n_estimators * 4) / 5) : 0;
                            }

                            struct WaveSched {
                                std::mutex mtx;
                                std::condition_variable cv;
                                int gpu_head = 0;
                                int cpu_tail = 0;
                                int inflight_waves = 0;
                                int waves_launched = 0;
                                int max_waves = 1;
                                int wave_sz = 40;
                                int min_wave = 12;
                                int b_next = 0;
                                int sm_w = 25;
                                int gpu_res = 0;
                                std::vector<int> ready;
                                std::size_t rhead = 0;
                                NSString* failure = nil;

                                // Signal the fitting thread instead of throwing from a Metal callback.
                                void fail(NSString* message) {
                                    std::lock_guard<std::mutex> lk(mtx);
                                    failure = message;
                                    inflight_waves = 0;
                                    cv.notify_all();
                                }
                            };
                            auto sched = std::make_shared<WaveSched>();
                            sched->cpu_tail = n_estimators;
                            sched->max_waves = max_waves;
                            sched->wave_sz = w2_sz;
                            sched->min_wave = min_wave;
                            sched->b_next = b_next;
                            sched->sm_w = sm_w;
                            sched->gpu_res = gpu_res;
                            sched->ready.reserve(std::size_t(n_estimators));

                            id<MTLCommandQueue> mq = eng->queue;
                            id<MTLComputePipelineState> p_tree = eng->persistent_tree;
                            id<MTLBuffer> b_qcol = bp.qcol_buf, b_qrow = bp.qrow_buf;
                            id<MTLBuffer> b_fk = bp.fk_buf, b_bmin = bp.bmin_buf;
                            id<MTLBuffer> b_b0 = bp.b0_buf, b_b1 = bp.b1_buf;
                            id<MTLBuffer> b_meta = bp.meta_buf, b_stk = bp.stk_buf;
                            id<MTLBuffer> b_node = bp.node_buf, b_cnt = bp.cnt_buf, b_ord = bp.ord_buf;

                            // Each completion handler keeps the launcher alive until it returns.
                            // Avoid a self-reference that needs clearing while a callback may still run.
                            using Launcher = std::function<void(int, int, int)>;
                            auto launch_wave = std::make_shared<Launcher>();
                            std::weak_ptr<Launcher> weak_launcher = launch_wave;
                            *launch_wave = [=](int start, int cnt, int budget) {
                                ForestGpuCfgHost cfgw{
                                    std::uint32_t(n), std::uint32_t(d), std::uint32_t(classes),
                                    std::uint32_t(max_depth), std::uint32_t(min_split), std::uint32_t(min_leaf),
                                    std::uint32_t(max_features), wb, wm, std::uint32_t(cnt),
                                    256u, hist_words, std::uint32_t(budget),
                                    std::uint32_t(start), std::uint32_t(sched->sm_w), 0u
                                };
                                id<MTLCommandBuffer> cb = [mq commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                if (!enc) {
                                    sched->fail(@"could not encode Metal forest training wave");
                                    return;
                                }
                                [enc setComputePipelineState:p_tree];
                                [enc setBuffer:b_qcol offset:0 atIndex:0];
                                [enc setBuffer:b_qrow offset:0 atIndex:1];
                                [enc setBuffer:b_fk offset:0 atIndex:2];
                                [enc setBuffer:b_bmin offset:0 atIndex:3];
                                [enc setBuffer:b_b0 offset:0 atIndex:4];
                                [enc setBuffer:b_b1 offset:0 atIndex:5];
                                [enc setBuffer:b_meta offset:0 atIndex:6];
                                [enc setBuffer:b_stk offset:0 atIndex:7];
                                [enc setBuffer:b_node offset:0 atIndex:8];
                                [enc setBuffer:b_cnt offset:0 atIndex:9];
                                [enc setBuffer:b_ord offset:0 atIndex:10];
                                [enc setBytes:&cfgw length:sizeof(cfgw) atIndex:11];
                                [enc setThreadgroupMemoryLength:dyn_tg_bytes atIndex:0];
                                [enc dispatchThreadgroups:MTLSizeMake(std::size_t(cnt), 1, 1)
                                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [enc endEncoding];
                                auto next_wave = weak_launcher.lock();
                                [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                                    if (completed.status != MTLCommandBufferStatusCompleted) {
                                        sched->fail(completed.error.localizedDescription
                                                    ?: @"Metal forest training wave failed");
                                        return;
                                    }
                                    int next_start = -1, next_cnt = 0, next_b = 0;
                                    {
                                        std::lock_guard<std::mutex> lk(sched->mtx);
                                        for (int i = 0; i < cnt; ++i) sched->ready.push_back(start + i);
                                        sched->inflight_waves = 0;
                                        const int rem = sched->cpu_tail - sched->gpu_head;
                                        if (sched->waves_launched < sched->max_waves && rem >= sched->min_wave) {
                                            next_cnt = std::min(sched->wave_sz, rem);
                                            next_start = sched->gpu_head;
                                            sched->gpu_head += next_cnt;
                                            sched->waves_launched += 1;
                                            sched->inflight_waves = 1;
                                            next_b = sched->b_next;
                                        }
                                        sched->cv.notify_all();
                                    }
                                    if (next_start >= 0) (*next_wave)(next_start, next_cnt, next_b);
                                }];
                                [cb commit];
                            };

                            // Launch Wave 1 immediately so GPU runs concurrently with CPU CSC build!
                            {
                                const int w1 = std::min(w1_sz, sched->cpu_tail - sched->gpu_head);
                                sched->gpu_head = w1;
                                sched->waves_launched = 1;
                                sched->inflight_waves = 1;
                                (*launch_wave)(0, w1, b1);
                            }

                            // Build sparse CSC (nnz <= 35%) on CPU in parallel while GPU Wave 1 is running.
                            const auto* qcol_p = static_cast<const std::uint8_t*>(bp.qcol_buf.contents);
                            const auto* fk_p = static_cast<const std::uint8_t*>(bp.fk_buf.contents);
                            const auto* nnz_p = static_cast<const std::uint32_t*>(bp.nnz_buf.contents);
                            bp.vs_vec.resize(static_cast<std::size_t>(d));
                            bp.csc_nnz.resize(static_cast<std::size_t>(d));
                            bp.csc_off.resize(static_cast<std::size_t>(d) + 1u);
                            std::size_t tot_csc = 0u;
                            for (int f = 0; f < d; ++f) {
                                bp.vs_vec[std::size_t(f)] = (nnz_p[f] * 5u <= std::uint32_t(n)) ? 1u : 0u;
                                const bool want_csc = (fk_p[f] == 2u) && (nnz_p[f] > 0u) &&
                                                      (nnz_p[f] * 20u <= std::uint32_t(n) * 7u);
                                bp.csc_nnz[std::size_t(f)] = want_csc ? int(nnz_p[f]) : 0;
                                bp.csc_off[std::size_t(f)] = tot_csc;
                                tot_csc += std::size_t(bp.csc_nnz[std::size_t(f)]);
                            }
                            bp.csc_off[std::size_t(d)] = tot_csc;
                            if (bp.csc_data.size() < tot_csc) bp.csc_data.resize(tot_csc);
                            if (tot_csc > 0u) {
                                parallel_for(std::size_t(d), workers, double(nd) * 2., [&](std::size_t f) {
                                    if (bp.csc_nnz[f] == 0) return;
                                    std::uint32_t* out_c = bp.csc_data.data() + bp.csc_off[f];
                                    const std::uint8_t* col = qcol_p + f * std::size_t(n);
                                    int pos = 0;
                                    for (int r = 0; r < n; ++r) {
                                        if (col[r]) out_c[pos++] = (std::uint32_t(r) << 8u) | std::uint32_t(col[r]);
                                    }
                                    bp.csc_nnz[f] = pos;
                                });
                            }

                            FastDsView ds_v;
                            ds_v.rows = n; ds_v.features = d; ds_v.classes = classes;
                            ds_v.qcol = qcol_p;
                            ds_v.qrow = static_cast<const std::uint8_t*>(bp.qrow_buf.contents);
                            ds_v.bmin = static_cast<const float*>(bp.bmin_buf.contents);
                            ds_v.kind = fk_p;
                            ds_v.very_sparse = bp.vs_vec.data();
                            ds_v.csc_nnz = bp.csc_nnz.data();
                            ds_v.csc_off = bp.csc_off.data();
                            ds_v.csc_data = tot_csc > 0u ? bp.csc_data.data() : nullptr;
                            ds_v.has_csc = (tot_csc > 0u);

                            const auto* gn_all = static_cast<const GpuNodeHost*>(bp.node_buf.contents);
                            const auto* gc_all = static_cast<const std::uint32_t*>(bp.cnt_buf.contents);
                            const auto* ord_all = static_cast<const std::uint16_t*>(bp.ord_buf.contents);
                            const int n_cpu_w = std::max(1, std::min(workers, n_estimators));

                            parallel_for(std::size_t(n_cpu_w), n_cpu_w, 1e9, [&](std::size_t) {
                                thread_local FastCpuWS cws;
                                while (true) {
                                    int t = -1, mode = 0;
                                    {
                                        std::unique_lock<std::mutex> lk(sched->mtx);
                                        while (true) {
                                            if (sched->failure) break;
                                            if (sched->rhead < sched->ready.size()) {
                                                t = sched->ready[sched->rhead++];
                                                mode = 1;
                                                break;
                                            }
                                            const int min_tail = (sched->waves_launched < sched->max_waves)
                                                ? std::max(sched->gpu_head, sched->gpu_res)
                                                : sched->gpu_head;
                                            if (sched->cpu_tail > min_tail) {
                                                t = --sched->cpu_tail;
                                                mode = 2;
                                                break;
                                            }
                                            if (sched->inflight_waves > 0) {
                                                sched->cv.wait(lk);
                                                continue;
                                            }
                                            mode = 0;
                                            break;
                                        }
                                    }
                                    if (mode == 0) break;
                                    if (mode == 1) {
                                        unpack_and_resume_gpu_tree(
                                            t, ds_v, fm, base_params, wb, wm, int(max_w),
                                            mp[t], gn_all, gc_all, sp_gpu, ord_all, b0_p, b1_p, cws, out_trees[std::size_t(t)]);
                                    } else {
                                        std::uint16_t ord_stack[1024];
                                        std::uint16_t* ord_loc = ord_stack;
                                        if (d > 1024) {
                                            if (int(cws.ord_heap.size()) < d) cws.ord_heap.resize(std::size_t(d));
                                            ord_loc = cws.ord_heap.data();
                                        }
                                        for (int f = 0; f < d; ++f) ord_loc[f] = std::uint16_t(f);

                                        const FrameGpuHost& fr = sp_gpu[std::size_t(t) * 64u];
                                        FastFrame rf{0, int(fr.sz), 0, 0, -1, false, std::int64_t(fr.tw), 0, {}};
                                        std::int64_t sq = 0;
                                        for (int c = 0; c < classes; ++c) {
                                            rf.cw[c] = std::int64_t(fr.cw[c]);
                                            sq += rf.cw[c] * rf.cw[c];
                                        }
                                        rf.squares = sq;
                                        cws.stk_vec.clear();
                                        cws.stk_vec.reserve(64u);
                                        cws.stk_vec.push_back(rf);

                                        auto& out = out_trees[std::size_t(t)];
                                        out.nodes.clear();
                                        out.counts_i32.clear();
                                        out.counts_f64.clear();
                                        out.weighted_f64 = false;
                                        out.depth = 0;
                                        const std::size_t est_nodes = (max_depth > 0 && max_depth <= 10)
                                            ? std::size_t(1u << (max_depth + 1))
                                            : std::size_t(std::min(n * 2, 14000));
                                        if (out.nodes.capacity() < est_nodes) out.nodes.reserve(est_nodes);
                                        if (out.counts_i32.capacity() < est_nodes * std::size_t(classes))
                                            out.counts_i32.reserve(est_nodes * std::size_t(classes));
                                        run_dfs_cpu_v8(ds_v, fm, base_params, wb, wm, int(max_w),
                                                       b0_p + mp[t].sb, b1_p + mp[t].sb, int(mp[t].na),
                                                       ord_loc, cws.stk_vec, mp[t].seed, cws, out);
                                    }
                                }
                            });
                            if (sched->failure) throw std::runtime_error(sched->failure.UTF8String);
                        }

                        if (scale_counts) {
                            for (int ti = 0; ti < n_estimators; ++ti) {
                                auto& bt = out_trees[std::size_t(ti)];
                                bt.counts_f64.resize(bt.counts_i32.size());
                                for (std::size_t j = 0; j < bt.counts_i32.size(); ++j)
                                    bt.counts_f64[j] = double(bt.counts_i32[j]) * sw_const;
                                bt.counts_i32.clear();
                                bt.weighted_f64 = true;
                            }
                        }
                        used_fast_persistent = true;
                        used_shared_trees = true;
                    }
                }

                if (!used_fast_persistent && gpu_mode == 1) {
                    // For device="auto", hand non-u8 / ineligible inputs back to CPU native engine
                    // (which validates NaN/Inf and uses exact quantile CPU histograms).
                    auto_fallback_cpu = true;
                } else if (!used_fast_persistent) {
                    if (shared_buf_lk.owns_lock()) shared_buf_lk.unlock();
                    local_trees.resize(static_cast<std::size_t>(n_estimators));
                    auto& trees = local_trees;
                    ForestDataset dataset;
                    dataset.build(x_ptr, n, d, classes, workers, true);

                    if (!dataset.use_binning || (!bootstrap && has_sw && !(sw_uniform && sw_const > 0.)) ||
                        (bootstrap && balanced_subsample != 0) ||
                        (bootstrap && bw.total_bound > INT32_MAX)) {
                        // Unsupported on GPU histogram path -> fall back cleanly on host for small/f64-weighted.
                        // (Explicit GPU caller validates weights before calling; small n < 64 still succeeds.)
                        const std::int32_t* seed_ptr = seeds.data<const std::int32_t>();
                        const double* cdf_ptr = cdf.empty() ? nullptr : cdf.data();
                        parallel_for(std::size_t(n_estimators), std::min(workers, n_estimators),
                                     double(n_estimators) * double(n) * 20., [&](std::size_t ti) {
                            const std::uint32_t tseed = std::uint32_t(seed_ptr[ti]);
                            const unsigned sseed = derive_splitter_seed(tseed);
                            ForestParams tp = base_params;
                            std::vector<std::int32_t> counts;
                            const std::int32_t* cptr = nullptr;
                            std::int64_t tw = n;
                            if (bootstrap) {
                                counts.resize(std::size_t(n));
                                generate_bootstrap_counts(tseed, n, n_samples_bootstrap, cdf_ptr, counts.data(),
                                                          mult_ptr);
                                cptr = counts.data();
                                tw = 0;
                                for (int i = 0; i < n; ++i) tw += counts[std::size_t(i)];
                            }
                            tp.min_weight_leaf = min_weight_fraction_leaf * double(tw);
                            IntTreeWorkspace ws;
                            build_tree_int(dataset, y_ptr, cptr, tp, sseed, ws, trees[ti]);
                            if (scale_counts) {
                                auto& bt = trees[ti];
                                bt.counts_f64.resize(bt.counts_i32.size());
                                for (std::size_t j = 0; j < bt.counts_i32.size(); ++j)
                                    bt.counts_f64[j] = double(bt.counts_i32[j]) * sw_const;
                                bt.counts_i32.clear();
                                bt.weighted_f64 = true;
                            }
                        });
                    } else {
                // Zero-copy borrow qbin on Metal shared memory!
                NSUInteger q_offset = 0;
                id<MTLBuffer> qbin_buf = borrow_buffer(
                    eng->device, dataset.qbin.data(), dataset.qbin.size(), q_offset);

                const std::int32_t* seed_ptr = seeds.data<const std::int32_t>();
                const double* cdf_ptr = cdf.empty() ? nullptr : cdf.data();
                const bool need_cnt = (min_leaf > 1);
                const std::size_t hist_cells = 256u * std::size_t(classes);
                const unsigned replicas = (classes <= 4) ? 4u : ((classes <= 8) ? 2u : 1u);
                const std::size_t tg_uints = std::size_t(replicas) * hist_cells + (need_cnt ? 256u : 0u);
                const std::size_t tg_bytes = ((tg_uints * sizeof(std::uint32_t)) + 15u) & ~std::size_t(15u);

                // Bound per-batch sample buffer to <= 96 MB so huge N stays memory-safe.
                const std::size_t est_bytes_per_tree = std::size_t(n) * 2u * sizeof(TreeSample);
                const int batch_trees = std::clamp(
                    int((96u * 1024u * 1024u) / std::max<std::size_t>(1u, est_bytes_per_tree)),
                    1, n_estimators);

                id<MTLBuffer> samples_buf = nil;
                id<MTLBuffer> single_tasks_buf = nil;
                id<MTLBuffer> tiled_tasks_buf = nil;
                id<MTLBuffer> hist_buf = nil;
                id<MTLBuffer> cnt_buf = nil;

                // GPU node size threshold: keep Metal focused on large high-throughput nodes
                // so launch latency doesn't dominate small subtrees.
                const int gpu_min_size = (classes <= 4) ? 8192 : 4096;
                constexpr std::uint32_t tile_rows = 4096u;
                constexpr int min_gpu_tasks = 16;

                // Reusable per-worker CPU workspaces for finishing small subtrees & Stage 2 refinement.
                struct WsPool {
                    std::mutex mu;
                    std::vector<std::unique_ptr<IntTreeWorkspace>> items;
                    std::unique_ptr<IntTreeWorkspace> acquire(int d, int k, int mf) {
                        std::lock_guard<std::mutex> lk(mu);
                        if (!items.empty()) {
                            auto p = std::move(items.back());
                            items.pop_back();
                            return p;
                        }
                        auto p = std::make_unique<IntTreeWorkspace>();
                        p->prepare(1, d, k, mf);
                        return p;
                    }
                    void release(std::unique_ptr<IntTreeWorkspace> p) {
                        std::lock_guard<std::mutex> lk(mu);
                        items.push_back(std::move(p));
                    }
                } ws_pool;

                for (int b0 = 0; b0 < n_estimators; b0 += batch_trees) {
                    const int b1 = std::min(b0 + batch_trees, n_estimators);
                    const int nb_trees = b1 - b0;

                    // 1. Generate bootstrap counts for this batch in parallel on CPU.
                    std::vector<std::vector<std::int32_t>> batch_counts(static_cast<std::size_t>(nb_trees));
                    std::vector<int> n_actives(std::size_t(nb_trees), 0);
                    std::vector<std::int32_t> max_ws(std::size_t(nb_trees), 1);

                    parallel_for(std::size_t(nb_trees), std::min(workers, nb_trees),
                                 double(nb_trees) * double(n) * 4., [&](std::size_t bi) {
                        if (bootstrap) {
                            auto& cnt = batch_counts[bi];
                            cnt.resize(std::size_t(n));
                            generate_bootstrap_counts(std::uint32_t(seed_ptr[b0 + int(bi)]),
                                                      n, n_samples_bootstrap, cdf_ptr, cnt.data(), mult_ptr);
                            int na = 0;
                            std::int32_t mw = 1;
                            for (int r = 0; r < n; ++r) {
                                if (cnt[std::size_t(r)] > 0) {
                                    ++na;
                                    if (cnt[std::size_t(r)] > mw) mw = cnt[std::size_t(r)];
                                }
                            }
                            n_actives[bi] = na;
                            max_ws[bi] = mw;
                        } else {
                            n_actives[bi] = n;
                            max_ws[bi] = 1;
                        }
                    });

                    std::int32_t batch_max_w = 1;
                    std::uint64_t total_active = 0;
                    std::vector<std::uint32_t> tree_bases(std::size_t(nb_trees), 0u);
                    for (int bi = 0; bi < nb_trees; ++bi) {
                        if (max_ws[std::size_t(bi)] > batch_max_w) batch_max_w = max_ws[std::size_t(bi)];
                        tree_bases[std::size_t(bi)] = std::uint32_t(total_active);
                        total_active += std::uint64_t(n_actives[std::size_t(bi)]);
                    }

                    const unsigned w_bits = std::max(1u, bit_width_u32(std::uint32_t(batch_max_w)));
                    const std::uint32_t w_mask = (w_bits == 32u) ? 0xffffffffu : ((std::uint32_t(1) << w_bits) - 1u);

                    ensure_mtl_buffer(eng->device, samples_buf,
                                      std::size_t(total_active) * 2u * sizeof(TreeSample));
                    auto* bank0 = static_cast<TreeSample*>(samples_buf.contents);
                    auto* bank1 = bank0 + total_active;

                    // 2. Pack active TreeSamples into shared bank0 & init DFS stacks in parallel.
                    std::vector<ActiveTreeState> states(static_cast<std::size_t>(nb_trees));
                    parallel_for(std::size_t(nb_trees), std::min(workers, nb_trees),
                                 double(total_active) * 4., [&](std::size_t bi) {
                        auto& st = states[bi];
                        st.tree_idx = b0 + int(bi);
                        st.sample_base = tree_bases[bi];
                        st.n_active = n_actives[bi];
                        st.seed = derive_splitter_seed(std::uint32_t(seed_ptr[st.tree_idx]));
                        st.order.resize(std::size_t(d));
                        st.constants.resize(std::size_t(d));
                        std::iota(st.order.begin(), st.order.end(), 0);
                        std::iota(st.constants.begin(), st.constants.end(), 0);

                        SmallCw root_cw;
                        root_cw.init_zero(classes);
                        std::int64_t rw = 0;
                        TreeSample* dst = bank0 + st.sample_base;
                        int pos = 0;
                        if (bootstrap) {
                            const auto& cnt = batch_counts[bi];
                            for (int r = 0; r < n; ++r) {
                                const std::int32_t w = cnt[std::size_t(r)];
                                if (w > 0) {
                                    const std::uint32_t c = std::uint32_t(y_ptr[r]);
                                    dst[pos++] = {std::uint32_t(r), (c << w_bits) | std::uint32_t(w)};
                                    root_cw[c] += w;
                                    rw += w;
                                }
                            }
                            std::vector<std::int32_t>().swap(batch_counts[bi]);
                        } else {
                            for (int r = 0; r < n; ++r) {
                                const std::uint32_t c = std::uint32_t(y_ptr[r]);
                                dst[pos++] = {std::uint32_t(r), (c << w_bits) | 1u};
                                ++root_cw[c];
                            }
                            rw = n;
                        }
                        st.root_w = rw;
                        st.min_weight_leaf = min_weight_fraction_leaf * double(rw);

                        auto& out = trees[std::size_t(st.tree_idx)];
                        out.nodes.clear();
                        out.counts_i32.clear();
                        out.counts_f64.clear();
                        out.weighted_f64 = false;
                        out.depth = 0;

                        if (st.n_active == 0) {
                            out.nodes.push_back({-1, -1, -2, 0, -2., 0.});
                            out.counts_i32.assign(std::size_t(classes), 0);
                            return;
                        }
                        std::int64_t rsq = 0;
                        for (int c = 0; c < classes; ++c) rsq += root_cw[c] * root_cw[c];
                        st.stack.push_back({0, st.n_active, 0, 0, -1, false, rw, rsq, std::move(root_cw)});
                    });

                    // 3. Lockstep DFS-Coalesced GPU rounds!
                    std::vector<int> ready_trees;
                    std::vector<HistTask> single_tasks;
                    std::vector<HistTask> tiled_tasks;
                    ready_trees.reserve(std::size_t(nb_trees));

                    for (;;) {
                        // Phase A: Advance all small nodes / leaves on CPU across 16 cores.
                        parallel_for(std::size_t(nb_trees), std::min(workers, nb_trees),
                                     double(nb_trees) * 20000., [&](std::size_t bi) {
                            if (states[bi].stack.empty()) return;
                            auto ws = ws_pool.acquire(d, classes, max_features);
                            advance_small_nodes_cpu(states[bi], dataset, bank0, bank1,
                                                    base_params, classes, w_bits, w_mask,
                                                    gpu_min_size, *ws,
                                                    trees[std::size_t(states[bi].tree_idx)]);
                            ws_pool.release(std::move(ws));
                        });

                        ready_trees.clear();
                        for (int bi = 0; bi < nb_trees; ++bi) {
                            if (!states[std::size_t(bi)].stack.empty()) ready_trees.push_back(bi);
                        }
                        if (ready_trees.empty()) break;

                        // If too few large nodes remain across the batch, finish cleanly on CPU!
                        if (int(ready_trees.size()) * max_features < min_gpu_tasks) {
                            parallel_for(ready_trees.size(), std::min(workers, int(ready_trees.size())),
                                         double(ready_trees.size()) * 100000., [&](std::size_t ri) {
                                const int bi = ready_trees[ri];
                                auto ws = ws_pool.acquire(d, classes, max_features);
                                advance_small_nodes_cpu(states[std::size_t(bi)], dataset, bank0, bank1,
                                                        base_params, classes, w_bits, w_mask,
                                                        INT_MAX, *ws,
                                                        trees[std::size_t(states[std::size_t(bi)].tree_idx)]);
                                ws_pool.release(std::move(ws));
                            });
                            break;
                        }

                        // Phase B: Speculatively draw candidate features for each ready tree's top DFS node.
                        single_tasks.clear();
                        tiled_tasks.clear();
                        std::uint32_t next_tiled_out = 0;
                        std::uint32_t next_single_out = 0;

                        // First assign tiled_out indices [0, num_tiled_hists), then single_out
                        // indices [num_tiled_hists, total_hists) so blit zero only touches tiled!
                        struct PendingSpec {
                            int bi;
                            int feature;
                            std::uint32_t sample_off;
                            std::uint32_t count;
                            bool is_tiled;
                        };
                        std::vector<PendingSpec> pending;
                        pending.reserve(ready_trees.size() * std::size_t(max_features));

                        std::vector<int> tmp_order(static_cast<std::size_t>(d));
                        for (int bi : ready_trees) {
                            auto& st = states[std::size_t(bi)];
                            st.spec_feats.clear();
                            const auto& top = st.stack.back();
                            const std::uint32_t s_off =
                                ((top.depth & 1) ? std::uint32_t(total_active) : 0u) +
                                st.sample_base + std::uint32_t(top.begin);
                            const bool is_tiled = (top.size > 8192);

                            // Copy (seed, order) to speculatively draw up to max_features binned columns.
                            unsigned sp_seed = st.seed;
                            std::copy(st.order.begin(), st.order.end(), tmp_order.begin());
                            const int known = top.known_constants;
                            int f_i = d, f_j = known, n_drawn = 0, n_visited = 0, n_spec = 0;
                            while (f_i > f_j && (n_visited < max_features || n_spec == 0)) {
                                ++n_visited;
                                if (sp_seed == 0u) sp_seed = 1u;
                                sp_seed ^= sp_seed << 13;
                                sp_seed ^= sp_seed >> 17;
                                sp_seed ^= sp_seed << 5;
                                int j = n_drawn + int((sp_seed & 0x7fffffffu) %
                                                      std::uint32_t(f_i - f_j + known - n_drawn));
                                if (j < known) {
                                    std::swap(tmp_order[std::size_t(n_drawn++)], tmp_order[std::size_t(j)]);
                                    continue;
                                }
                                j += f_j - known;
                                const int f = tmp_order[std::size_t(j)];
                                const FeatKind fk = dataset.kind[std::size_t(f)];
                                if (fk == FeatKind::Constant) {
                                    std::swap(tmp_order[std::size_t(f_j++)], tmp_order[std::size_t(j)]);
                                    continue;
                                }
                                ++n_spec;
                                std::swap(tmp_order[std::size_t(--f_i)], tmp_order[std::size_t(j)]);
                                if (fk == FeatKind::ExactBinned || fk == FeatKind::QuantileBinned) {
                                    pending.push_back({bi, f, s_off, std::uint32_t(top.size), is_tiled});
                                }
                            }
                        }

                        std::uint32_t n_tiled_hists = 0;
                        for (const auto& ps : pending)
                            if (ps.is_tiled) ++n_tiled_hists;
                        next_tiled_out = 0;
                        next_single_out = n_tiled_hists;

                        for (const auto& ps : pending) {
                            auto& st = states[std::size_t(ps.bi)];
                            if (ps.is_tiled) {
                                const std::uint32_t oid = next_tiled_out++;
                                st.spec_feats.push_back({ps.feature, int(oid)});
                                for (std::uint32_t off = 0; off < ps.count; off += tile_rows) {
                                    const std::uint32_t cnt = std::min(tile_rows, ps.count - off);
                                    tiled_tasks.push_back({ps.sample_off + off, cnt,
                                                           std::uint32_t(ps.feature), oid});
                                }
                            } else {
                                const std::uint32_t oid = next_single_out++;
                                st.spec_feats.push_back({ps.feature, int(oid)});
                                single_tasks.push_back({ps.sample_off, ps.count,
                                                        std::uint32_t(ps.feature), oid});
                            }
                        }

                        const std::uint32_t total_hists = next_single_out;

                        // Phase C: Submit ONE Metal command buffer for ALL histograms in this round!
                        if (total_hists > 0) {
                            ensure_mtl_buffer(eng->device, hist_buf,
                                              std::size_t(total_hists) * hist_cells * sizeof(std::uint32_t));
                            if (need_cnt) {
                                ensure_mtl_buffer(eng->device, cnt_buf,
                                                  std::size_t(total_hists) * 256u * sizeof(std::uint32_t));
                            } else {
                                ensure_mtl_buffer(eng->device, cnt_buf, 64u);
                            }

                            id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
                            if (!cmd) throw std::runtime_error("could not create Metal forest command buffer");

                            if (n_tiled_hists > 0) {
                                id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                                if (!blit) throw std::runtime_error("could not clear Metal forest histograms");
                                [blit fillBuffer:hist_buf
                                           range:NSMakeRange(0, std::size_t(n_tiled_hists) * hist_cells * sizeof(std::uint32_t))
                                           value:0];
                                if (need_cnt) {
                                    [blit fillBuffer:cnt_buf
                                               range:NSMakeRange(0, std::size_t(n_tiled_hists) * 256u * sizeof(std::uint32_t))
                                               value:0];
                                }
                                [blit endEncoding];
                            }

                            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                            if (!enc) throw std::runtime_error("could not encode Metal forest histograms");

                            if (!tiled_tasks.empty()) {
                                ensure_mtl_buffer(eng->device, tiled_tasks_buf,
                                                  tiled_tasks.size() * sizeof(HistTask));
                                std::memcpy(tiled_tasks_buf.contents, tiled_tasks.data(),
                                            tiled_tasks.size() * sizeof(HistTask));
                                HistConfig cfg{std::uint32_t(n), std::uint32_t(classes), w_bits, w_mask,
                                               need_cnt ? 1u : 0u, replicas,
                                               std::uint32_t(tiled_tasks.size()), 0u};
                                [enc setComputePipelineState:eng->hist_tiled];
                                [enc setBuffer:qbin_buf offset:q_offset atIndex:0];
                                [enc setBuffer:samples_buf offset:0 atIndex:1];
                                [enc setBuffer:tiled_tasks_buf offset:0 atIndex:2];
                                [enc setBuffer:hist_buf offset:0 atIndex:3];
                                [enc setBuffer:cnt_buf offset:0 atIndex:4];
                                [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
                                [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
                                [enc dispatchThreadgroups:MTLSizeMake(tiled_tasks.size(), 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }

                            if (!single_tasks.empty()) {
                                ensure_mtl_buffer(eng->device, single_tasks_buf,
                                                  single_tasks.size() * sizeof(HistTask));
                                std::memcpy(single_tasks_buf.contents, single_tasks.data(),
                                            single_tasks.size() * sizeof(HistTask));
                                HistConfig cfg{std::uint32_t(n), std::uint32_t(classes), w_bits, w_mask,
                                               need_cnt ? 1u : 0u, replicas,
                                               std::uint32_t(single_tasks.size()), 0u};
                                [enc setComputePipelineState:eng->hist_single];
                                [enc setBuffer:qbin_buf offset:q_offset atIndex:0];
                                [enc setBuffer:samples_buf offset:0 atIndex:1];
                                [enc setBuffer:single_tasks_buf offset:0 atIndex:2];
                                [enc setBuffer:hist_buf offset:0 atIndex:3];
                                [enc setBuffer:cnt_buf offset:0 atIndex:4];
                                [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
                                [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
                                [enc dispatchThreadgroups:MTLSizeMake(single_tasks.size(), 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }

                            [enc endEncoding];
                            [cmd commit];
                            wait_for_forest_command(cmd, "Metal forest histogram dispatch failed");
                        }

                        // Phase D: Parallel across ready trees on CPU — replay exact RNG over GPU
                        // histograms, run exact Stage 2 refinement, partition, and push children!
                        const auto* gpu_hists = total_hists ? static_cast<const std::uint32_t*>(hist_buf.contents) : nullptr;
                        const auto* gpu_cnts = (total_hists && need_cnt) ? static_cast<const std::uint32_t*>(cnt_buf.contents) : nullptr;

                        parallel_for(ready_trees.size(), std::min(workers, int(ready_trees.size())),
                                     double(ready_trees.size()) * 50000., [&](std::size_t ri) {
                            const int bi = ready_trees[ri];
                            auto& st = states[std::size_t(bi)];
                            auto& out = trees[std::size_t(st.tree_idx)];
                            auto ws = ws_pool.acquire(d, classes, max_features);

                            IntTreeWorkspace::Frame t = std::move(st.stack.back());
                            st.stack.pop_back();

                            const int node_id = int(out.nodes.size());
                            if (t.parent >= 0) {
                                (t.left_child ? out.nodes[std::size_t(t.parent)].left
                                              : out.nodes[std::size_t(t.parent)].right) = node_id;
                            }
                            if (t.depth > out.depth) out.depth = t.depth;
                            const double impurity = gini_i64(t.squares, t.total_w);
                            out.nodes.push_back({-1, -1, -2, t.size, -2., impurity});
                            for (int c = 0; c < classes; ++c) out.counts_i32.push_back(Index(t.cw[c]));

                            const TreeSample* src = ((t.depth & 1) ? bank1 : bank0) + st.sample_base + t.begin;
                            IntBestSplit best;
                            const int known = t.known_constants;
                            int f_i = d, f_j = known, n_drawn = 0, n_visited = 0, n_sampled = 0;

                            struct RefineItem {
                                int f;
                                int order_idx;
                                int mode;  // 0 = quantile refine (ptr), 1 = single-bin direct
                                const std::uint32_t* hw;
                                const std::uint32_t* hcnt;
                            };
                            std::vector<RefineItem> refine_items;
                            refine_items.reserve(std::size_t(max_features));
                            int extra_slot = 0;

                            auto find_gpu_out = [&](int f) noexcept -> int {
                                for (const auto& sf : st.spec_feats) {
                                    if (sf.feature == f) return sf.out_idx;
                                }
                                return -1;
                            };

                            while (f_i > f_j && (n_visited < max_features || n_sampled == 0)) {
                                ++n_visited;
                                if (st.seed == 0u) st.seed = 1u;
                                st.seed ^= st.seed << 13;
                                st.seed ^= st.seed >> 17;
                                st.seed ^= st.seed << 5;
                                int j = n_drawn + int((st.seed & 0x7fffffffu) %
                                                      std::uint32_t(f_i - f_j + known - n_drawn));
                                if (j < known) {
                                    std::swap(st.order[std::size_t(n_drawn++)], st.order[std::size_t(j)]);
                                    continue;
                                }
                                j += f_j - known;
                                const int f = st.order[std::size_t(j)];
                                const FeatKind fk = dataset.kind[std::size_t(f)];
                                if (fk == FeatKind::Constant) {
                                    std::swap(st.order[std::size_t(f_j++)], st.order[std::size_t(j)]);
                                    continue;
                                }
                                if (fk == FeatKind::Binary) {
                                    if (!eval_binary_int(dataset, f, n_sampled, src, t.size, classes,
                                                         w_bits, w_mask, t.total_w, t.cw.data(),
                                                         min_leaf, st.min_weight_leaf, best)) {
                                        std::swap(st.order[std::size_t(f_j++)], st.order[std::size_t(j)]);
                                        continue;
                                    }
                                    ++n_sampled;
                                    std::swap(st.order[std::size_t(--f_i)], st.order[std::size_t(j)]);
                                    continue;
                                }

                                const int gpu_oid = find_gpu_out(f);
                                const std::uint32_t* hw = nullptr;
                                const std::uint32_t* hcnt = nullptr;
                                if (gpu_oid >= 0) {
                                    hw = gpu_hists + std::size_t(gpu_oid) * hist_cells;
                                    hcnt = need_cnt ? (gpu_cnts + std::size_t(gpu_oid) * 256u) : nullptr;
                                } else {
                                    // Rare fallback when all speculative draws were locally constant.
                                    const int nb = dataset.n_bins[std::size_t(f)];
                                    std::uint32_t* dst_w;
                                    std::uint32_t* dst_c;
                                    if (fk == FeatKind::QuantileBinned) {
                                        if (ws->cand_hists.size() < std::size_t(extra_slot + 1) * hist_cells) {
                                            ws->cand_hists.resize(std::size_t(extra_slot + 1) * hist_cells);
                                            ws->cand_cnts.resize(std::size_t(extra_slot + 1) * 256u);
                                        }
                                        dst_w = ws->cand_hists.data() + std::size_t(extra_slot) * hist_cells;
                                        dst_c = ws->cand_cnts.data() + std::size_t(extra_slot) * 256u;
                                        ++extra_slot;
                                    } else {
                                        dst_w = ws->scratch_w.data();
                                        dst_c = ws->scratch_cnt.data();
                                    }
                                    build_int_histogram(dataset, f, src, t.size, nb, classes,
                                                        w_bits, w_mask, need_cnt, dst_w, dst_c);
                                    hw = dst_w;
                                    hcnt = dst_c;
                                }

                                const int status = scan_int_histogram_boundaries(
                                    dataset, f, t.size, classes, t.total_w, t.cw.data(),
                                    hw, hcnt, need_cnt, min_leaf, st.min_weight_leaf, n_sampled, best);
                                if (status == -1) {
                                    std::swap(st.order[std::size_t(f_j++)], st.order[std::size_t(j)]);
                                    continue;
                                }
                                if (status == 0) {
                                    const float* __restrict cx = dataset.col_x(f);
                                    float lo = cx[src[0].row], hi = lo;
                                    for (int i = 1; i < t.size; ++i) {
                                        const float v = cx[src[i].row];
                                        if (v < lo) lo = v;
                                        if (v > hi) hi = v;
                                    }
                                    if (hi <= lo + feature_tolerance) {
                                        std::swap(st.order[std::size_t(f_j++)], st.order[std::size_t(j)]);
                                        continue;
                                    }
                                    refine_items.push_back({f, n_sampled, 1, nullptr, nullptr});
                                    ++n_sampled;
                                    std::swap(st.order[std::size_t(--f_i)], st.order[std::size_t(j)]);
                                    continue;
                                }
                                if (fk == FeatKind::QuantileBinned) {
                                    refine_items.push_back({f, n_sampled, 0, hw, hcnt});
                                }
                                ++n_sampled;
                                std::swap(st.order[std::size_t(--f_i)], st.order[std::size_t(j)]);
                            }

                            for (const auto& item : refine_items) {
                                if (item.mode == 1) {
                                    eval_direct_int(dataset, item.f, item.order_idx, src, t.size,
                                                    classes, w_bits, w_mask, t.total_w, t.cw.data(),
                                                    min_leaf, st.min_weight_leaf, *ws, best);
                                } else {
                                    refine_int_quantile_feature(dataset, item.f, item.order_idx,
                                                                src, t.size, classes, w_bits, w_mask,
                                                                t.total_w, t.cw.data(), item.hw, item.hcnt,
                                                                need_cnt, min_leaf, st.min_weight_leaf,
                                                                *ws, best);
                                }
                            }

                            std::copy_n(st.constants.begin(), known, st.order.begin());
                            std::copy(st.order.begin() + known, st.order.begin() + f_j,
                                      st.constants.begin() + known);
                            const int new_known = f_j;

                            if (best.feature >= 0) {
                                const double tw_d = double(t.total_w);
                                const double gain = (tw_d / double(st.root_w)) * std::fma(
                                    -double(best.left_w) / tw_d, best.left_gini,
                                    std::fma(-double(best.right_w) / tw_d, best.right_gini, impurity));
                                if (gain + eps >= min_decrease) {
                                    TreeSample* dst = ((t.depth & 1) ? bank0 : bank1) + st.sample_base + t.begin;
                                    if (int(ws->part_right.size()) < t.size) ws->part_right.resize(std::size_t(t.size));
                                    int left_n = 0;
                                    SmallCw lcw, rcw;
                                    double threshold = 0.;
                                    partition_samples_int(dataset, best, src, t.size, dst, ws->part_right.data(),
                                                          classes, w_bits, w_mask, t.cw.data(),
                                                          left_n, lcw, rcw, threshold);
                                    const int right_n = t.size - left_n;

                                    out.nodes[std::size_t(node_id)].feature = best.feature;
                                    out.nodes[std::size_t(node_id)].threshold = threshold;

                                    std::int64_t lsq = 0, rsq = 0;
                                    for (int c = 0; c < classes; ++c) {
                                        lsq += lcw[c] * lcw[c];
                                        rsq += rcw[c] * rcw[c];
                                    }
                                    st.stack.push_back({t.begin + left_n, right_n, t.depth + 1, new_known,
                                                        node_id, false, best.right_w, rsq, std::move(rcw)});
                                    st.stack.push_back({t.begin, left_n, t.depth + 1, new_known,
                                                        node_id, true, best.left_w, lsq, std::move(lcw)});
                                }
                            }
                            ws_pool.release(std::move(ws));
                        });
                    }

                    // Scale by a uniform non-unit sample weight.
                    if (scale_counts) {
                        for (int ti = b0; ti < b1; ++ti) {
                            auto& bt = trees[std::size_t(ti)];
                            bt.counts_f64.resize(bt.counts_i32.size());
                            for (std::size_t j = 0; j < bt.counts_i32.size(); ++j)
                                bt.counts_f64[j] = double(bt.counts_i32[j]) * sw_const;
                            bt.counts_i32.clear();
                            bt.weighted_f64 = true;
                        }
                    }
                }
                }
                }
            }
        } catch (...) {
            error = std::current_exception();
        }
    }
    Py_END_ALLOW_THREADS

    if (error) return raise_exception(error);
    if (no_device || auto_fallback_cpu) Py_RETURN_NONE;

    const auto& final_trees = used_shared_trees ? active_bp->trees : local_trees;
    return pack_trees_to_python(final_trees, n_estimators, workers);
}

// ---------------------------------------------------------------------------
// Metal GPU Flat BFS Forest Inference (prepare_query & predict_forest)
// ---------------------------------------------------------------------------

struct MetalForestPlan {
    id<MTLBuffer> nodes[2] = {nil, nil};  // [0]=f32, [1]=f64
    id<MTLBuffer> tree_offsets = nil;
    id<MTLBuffer> leaf_probs = nil;
    id<MTLBuffer> payload_buf = nil;
    std::uint32_t n_trees = 0;
    std::uint32_t n_features = 0;
    std::uint32_t n_classes = 0;
    std::uint32_t payload_width = 0;
};

void destroy_metal_plan(PyObject* capsule) {
    auto* plan = static_cast<MetalForestPlan*>(PyCapsule_GetPointer(capsule, metal_query_capsule));
    if (!plan) {
        PyErr_Clear();
        return;
    }
    @autoreleasepool {
        delete plan;
    }
}

inline std::uint32_t key32(float value) noexcept {
    std::uint32_t b = 0;
    if (value != 0.f) std::memcpy(&b, &value, sizeof(b));
    return b ^ ((b >> 31) ? UINT32_MAX : 0x80000000u);
}

inline std::uint64_t key64(double value) noexcept {
    std::uint64_t b = 0;
    if (value != 0.) std::memcpy(&b, &value, sizeof(b));
    return b ^ ((b >> 63) ? UINT64_MAX : (std::uint64_t(1) << 63));
}

inline Float2 split_df(double v) noexcept {
    const float hi = float(v);
    const float lo = float(v - double(hi));
    return {hi, lo};
}

inline Node load_packed_node(const char* bytes, Index id) noexcept {
    Node node;
    std::memcpy(&node, bytes + std::size_t(id) * sizeof(Node), sizeof(Node));
    return node;
}

PyObject* prepare_query(PyObject*, PyObject* args) {
    if (!check_metal_process()) return nullptr;
    PyObject *packed_list, *values_list, *payload_obj;
    PyObject *f64_flags_obj = Py_None;
    int n_features, n_classes;
    int is_counts = 0;
    int n_threads = 0;
    if (!PyArg_ParseTuple(args, "O!O!Oii|pOi", &PyList_Type, &packed_list,
                          &PyList_Type, &values_list, &payload_obj,
                          &n_features, &n_classes, &is_counts, &f64_flags_obj, &n_threads)) {
        return nullptr;
    }
    const Py_ssize_t n_trees = PyList_GET_SIZE(packed_list);
    if (n_trees <= 0 || PyList_GET_SIZE(values_list) != n_trees || n_features <= 0 || n_classes <= 0) {
        PyErr_SetString(PyExc_ValueError, "invalid Metal forest query inputs");
        return nullptr;
    }

    const char* payload_ptr = nullptr;
    std::uint32_t payload_width = 0;
    if (payload_obj != Py_None) {
        if (!PyBytes_Check(payload_obj) || PyBytes_GET_SIZE(payload_obj) <= 0 ||
            (std::size_t(PyBytes_GET_SIZE(payload_obj)) % std::size_t(n_classes)) != 0) {
            PyErr_SetString(PyExc_ValueError, "invalid class payload");
            return nullptr;
        }
        payload_ptr = PyBytes_AS_STRING(payload_obj);
        payload_width = std::uint32_t(std::size_t(PyBytes_GET_SIZE(payload_obj)) / std::size_t(n_classes));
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
        const Py_ssize_t nb = PyBytes_GET_SIZE(p_obj);
        if (nb <= 0 || (nb % Py_ssize_t(sizeof(Node))) != 0) {
            PyErr_SetString(PyExc_ValueError, "invalid packed tree size");
            return nullptr;
        }
        const std::size_t cnt = std::size_t(nb) / sizeof(Node);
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

    if (total_nodes > std::size_t(INT32_MAX)) return PyErr_NoMemory();

    const int workers = (n_threads > 0)
        ? mlx_radius::clamp_threads(n_threads)
        : int(std::max(1u, std::thread::hardware_concurrency()));

    std::unique_ptr<MetalForestPlan> plan;
    std::exception_ptr error;
    bool no_device = false;

    Py_BEGIN_ALLOW_THREADS
    @autoreleasepool {
        try {
            ForestEngine* eng = get_engine();
            if (!eng) {
                no_device = true;
            } else {
                plan = std::make_unique<MetalForestPlan>();
                plan->n_trees = std::uint32_t(n_trees);
                plan->n_features = std::uint32_t(n_features);
                plan->n_classes = std::uint32_t(n_classes);
                plan->payload_width = payload_width;

                const std::size_t nodes_bytes = total_nodes * sizeof(MetalForestNode);
                plan->nodes[0] = [eng->device newBufferWithLength:nodes_bytes options:MTLResourceStorageModeShared];
                plan->nodes[1] = [eng->device newBufferWithLength:nodes_bytes options:MTLResourceStorageModeShared];
                plan->tree_offsets = [eng->device newBufferWithLength:std::size_t(n_trees) * sizeof(std::uint32_t)
                                                              options:MTLResourceStorageModeShared];
                if (!plan->nodes[0] || !plan->nodes[1] || !plan->tree_offsets) throw std::bad_alloc();

                // Binary count trees keep p0 inline. A pre-normalized tree can
                // have p0 == 1 and p1 > 0, so store its p1 independently.
                const std::size_t lp_width = n_classes > 2 ? n_classes : (n_classes == 2 && !is_counts);
                const std::size_t lp_bytes = std::max<std::size_t>(64u, total_leaves * lp_width * sizeof(Float2));
                plan->leaf_probs = [eng->device newBufferWithLength:lp_bytes
                                                            options:MTLResourceStorageModeShared];
                if (!plan->leaf_probs) throw std::bad_alloc();
                if (payload_ptr) {
                    plan->payload_buf = [eng->device newBufferWithBytes:payload_ptr
                                                                 length:std::size_t(n_classes) * payload_width
                                                                options:MTLResourceStorageModeShared];
                } else {
                    plan->payload_buf = [eng->device newBufferWithLength:64u
                                                                 options:MTLResourceStorageModeShared];
                }
                if (!plan->payload_buf) throw std::bad_alloc();

                auto* n32 = static_cast<MetalForestNode*>(plan->nodes[0].contents);
                auto* n64 = static_cast<MetalForestNode*>(plan->nodes[1].contents);
                auto* toff = static_cast<std::uint32_t*>(plan->tree_offsets.contents);
                auto* lp_dst = static_cast<Float2*>(plan->leaf_probs.contents);

                std::vector<std::size_t> leaf_offsets(static_cast<std::size_t>(n_trees));
                std::size_t off = 0, loff = 0;
                for (Py_ssize_t t = 0; t < n_trees; ++t) {
                    toff[t] = std::uint32_t(off);
                    leaf_offsets[std::size_t(t)] = loff;
                    off += node_counts[std::size_t(t)];
                    loff += (node_counts[std::size_t(t)] + 1u) / 2u;
                }

                parallel_for(std::size_t(n_trees), std::min(workers, int(n_trees)),
                             double(total_nodes) * 18., [&](std::size_t t) {
                    const char* bytes = packed_ptrs[t];
                    const std::size_t count = node_counts[t];
                    const std::size_t max_leaves = (count + 1u) / 2u;
                    const std::size_t base_off = std::size_t(toff[t]);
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

                    MetalForestNode* d32 = n32 + base_off;
                    MetalForestNode* d64 = n64 + base_off;
                    std::size_t leaf_local = 0;

                    for (std::size_t i = 0; i < ids.size(); ++i) {
                        const std::uint32_t id = ids[i];
                        const Node p = load_packed_node(bytes, Index(id));
                        MetalForestNode mn{};
                        if (p.left == -1) {
                            if (p.right != -1) throw InputError("invalid leaf");
                            if (leaf_local >= max_leaves) throw InputError("invalid leaf count");
                            mn.column = query_leaf_bit | id;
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
                                    const std::size_t lidx = base_leaf + leaf_local;
                                    lp_dst[lidx] = split_df(vals[std::size_t(id) * 2u + 1u]);
                                    mn.child = std::uint32_t(lidx + 1u);
                                }
                                const Float2 df = split_df(p0);
                                std::memcpy(&mn.lo, &df.x, 4);
                                std::memcpy(&mn.hi, &df.y, 4);
                            } else if (n_classes == 1) {
                                const Float2 df = split_df(is_counts ? 1. : vals[std::size_t(id)]);
                                std::memcpy(&mn.lo, &df.x, 4);
                                std::memcpy(&mn.hi, &df.y, 4);
                            } else {
                                const std::size_t lidx = base_leaf + leaf_local;
                                mn.child = std::uint32_t(lidx);
                                Float2* dst_p = lp_dst + lidx * std::size_t(n_classes);
                                if (is_counts) {
                                    double tot = 0.;
                                    if (f64_c) {
                                        const double* sp = cnt64 + std::size_t(id) * std::size_t(n_classes);
                                        for (int c = 0; c < n_classes; ++c) tot += sp[c];
                                        for (int c = 0; c < n_classes; ++c) dst_p[c] = split_df(sp[c] / tot);
                                    } else {
                                        const std::int32_t* sp = cnt32 + std::size_t(id) * std::size_t(n_classes);
                                        for (int c = 0; c < n_classes; ++c) tot += double(sp[c]);
                                        for (int c = 0; c < n_classes; ++c) dst_p[c] = split_df(double(sp[c]) / tot);
                                    }
                                } else {
                                    const double* src_p = vals + std::size_t(id) * std::size_t(n_classes);
                                    for (int c = 0; c < n_classes; ++c) dst_p[c] = split_df(src_p[c]);
                                }
                            }
                            ++leaf_local;
                            d32[i] = d64[i] = mn;
                            continue;
                        }
                        if (p.left <= int(id) || p.right <= int(id) || std::size_t(p.left) >= count ||
                            std::size_t(p.right) >= count || p.left == p.right ||
                            seen[std::size_t(p.left)] || seen[std::size_t(p.right)] ||
                            p.feature < 0 || std::uint32_t(p.feature) >= plan->n_features ||
                            !std::isfinite(p.threshold) ||
                            std::abs(p.threshold) > std::numeric_limits<float>::max()) {
                            throw InputError("invalid tree node");
                        }
                        seen[std::size_t(p.left)] = seen[std::size_t(p.right)] = 1u;
                        mn.column = std::uint32_t(p.feature);
                        mn.child = std::uint32_t(ids.size()) |
                            (load_packed_node(bytes, p.left).samples <= load_packed_node(bytes, p.right).samples
                             ? query_leaf_bit : 0u);
                        ids.push_back(std::uint32_t(p.left));
                        ids.push_back(std::uint32_t(p.right));

                        float f = float(p.threshold);
                        if (double(f) > p.threshold) f = std::nextafter(f, -INFINITY);
                        mn.lo = key32(f);
                        mn.hi = 0u;
                        d32[i] = mn;

                        const float upper = std::nextafter(f, INFINITY);
                        double cutoff = std::isinf(upper) ? (std::ldexp(1., 128) - std::ldexp(1., 103))
                                                           : (double(f) + double(upper)) * .5;
                        std::uint32_t bits;
                        std::memcpy(&bits, &f, sizeof(bits));
                        if (bits & 1u) cutoff = std::nextafter(cutoff, -INFINITY);
                        const std::uint64_t k64 = key64(cutoff);
                        mn.lo = std::uint32_t(k64);
                        mn.hi = std::uint32_t(k64 >> 32);
                        d64[i] = mn;
                    }
                    if (ids.size() != count) throw InputError("unreachable tree nodes");
                });
            }
        } catch (...) {
            error = std::current_exception();
        }
    }
    Py_END_ALLOW_THREADS

    if (error) return raise_exception(error);
    if (no_device) Py_RETURN_NONE;
    PyObject* capsule = PyCapsule_New(plan.get(), metal_query_capsule, destroy_metal_plan);
    if (capsule) plan.release();
    return capsule;
}

// Output buffer pool matching _tree_metal_query.mm for zero-copy shared output views.
struct OutputPool {
    static constexpr std::size_t max_buffers = 4;
    static constexpr std::size_t max_total_bytes = 32u * 1024u * 1024u;
    std::mutex mu;
    std::vector<id<MTLBuffer>> free_list;
    std::size_t total_bytes = 0;

    id<MTLBuffer> acquire(id<MTLDevice> dev, std::size_t needed) {
        {
            std::lock_guard<std::mutex> lk(mu);
            std::size_t best = free_list.size(), best_len = 0;
            for (std::size_t i = 0; i < free_list.size(); ++i) {
                const std::size_t len = std::size_t(free_list[i].length);
                if (len >= needed && (needed > SIZE_MAX / 2 || len <= needed * 2)) {
                    if (best == free_list.size() || len <= best_len) {
                        best = i;
                        best_len = len;
                    }
                }
            }
            if (best < free_list.size()) {
                id<MTLBuffer> b = free_list[best];
                free_list.erase(free_list.begin() + std::ptrdiff_t(best));
                total_bytes -= best_len;
                return b;
            }
        }
        id<MTLBuffer> b = [dev newBufferWithLength:needed options:MTLResourceStorageModeShared];
        if (!b) throw std::bad_alloc();
        return b;
    }

    void release(id<MTLBuffer> b) noexcept {
        if (!b) return;
        const std::size_t len = std::size_t(b.length);
        if (len == 0 || len > max_total_bytes) return;
        id<MTLBuffer> evicted[max_buffers];
        std::size_t n_ev = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            while (!free_list.empty() &&
                   (free_list.size() >= max_buffers || total_bytes + len > max_total_bytes)) {
                total_bytes -= std::size_t(free_list.front().length);
                evicted[n_ev++] = free_list.front();
                free_list.erase(free_list.begin());
            }
            free_list.push_back(b);
            total_bytes += len;
        }
    }
};

OutputPool& output_pool() {
    static auto* pool = new OutputPool();
    return *pool;
}

struct OutputObj {
    PyObject_HEAD
    void* owner;
    char* data;
    Py_ssize_t length;
};

void destroy_output(PyObject* obj) {
    auto* o = reinterpret_cast<OutputObj*>(obj);
    if (o->owner) {
        @autoreleasepool {
            id<MTLBuffer> buf = CFBridgingRelease(o->owner);
            o->owner = nullptr;
            output_pool().release(buf);
        }
    }
    Py_TYPE(obj)->tp_free(obj);
}

int get_output_buf(PyObject* obj, Py_buffer* view, int flags) {
    auto* o = reinterpret_cast<OutputObj*>(obj);
    return PyBuffer_FillInfo(view, obj, o->data, o->length, 0, flags);
}

PyBufferProcs output_buffer_api{get_output_buf, nullptr};
PyTypeObject output_type = {PyVarObject_HEAD_INIT(nullptr, 0)};

PyObject* predict_forest(PyObject*, PyObject* args) {
    if (!check_metal_process()) return nullptr;
    PyObject *capsule, *x_obj;
    int mode, use_payload, finite, doubles;
    if (!PyArg_ParseTuple(args, "OOippp", &capsule, &x_obj, &mode, &use_payload, &finite, &doubles))
        return nullptr;

    auto* plan = static_cast<MetalForestPlan*>(PyCapsule_GetPointer(capsule, metal_query_capsule));
    if (!plan) return nullptr;

    Buffer x;
    if (!get_buffer(x_obj, x, false, "X", doubles ? DType::f64 : DType::f32, 2)) return nullptr;
    const Py_ssize_t rows = x.dim(0);
    if (rows <= 0 || rows > UINT32_MAX || std::uint32_t(x.dim(1)) != plan->n_features ||
        mode < 0 || mode > 2) {
        PyErr_SetString(PyExc_ValueError, "invalid Metal forest query shape or mode");
        return nullptr;
    }

    const std::uint32_t width = (mode == 1 && use_payload) ? plan->payload_width : 0u;
    Py_ssize_t row_bytes = 0;
    if (mode == 0) row_bytes = Py_ssize_t(plan->n_classes) * Py_ssize_t(sizeof(double));
    else if (mode == 1) row_bytes = width ? Py_ssize_t(width) : Py_ssize_t(sizeof(Py_ssize_t));
    else row_bytes = Py_ssize_t(plan->n_trees) * Py_ssize_t(sizeof(Py_ssize_t));

    if (rows > (PY_SSIZE_T_MAX - 16) / row_bytes) return PyErr_NoMemory();
    const std::size_t result_size = std::size_t(rows) * std::size_t(row_bytes);

    id<MTLBuffer> out = nil;
    std::exception_ptr error;
    bool valid = false;

    Py_BEGIN_ALLOW_THREADS
    @autoreleasepool {
        try {
            ForestEngine* eng = get_engine();
            if (!eng) throw std::runtime_error("Metal device unavailable");
            NSUInteger x_off = 0;
            id<MTLBuffer> input = borrow_buffer(eng->device, x.view.buf, std::size_t(x.view.len), x_off);
            out = output_pool().acquire(eng->device, 16u + result_size);
            *static_cast<std::uint32_t*>(out.contents) = 0u;

            id<MTLCommandBuffer> cmd = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) throw std::runtime_error("could not encode Metal forest query");
            [enc setComputePipelineState:doubles ? eng->query_f64 : eng->query_f32];
            [enc setBuffer:input offset:x_off atIndex:0];
            [enc setBuffer:plan->nodes[doubles] offset:0 atIndex:1];
            [enc setBuffer:plan->tree_offsets offset:0 atIndex:2];
            [enc setBuffer:plan->leaf_probs offset:0 atIndex:3];
            [enc setBuffer:plan->payload_buf offset:0 atIndex:4];
            [enc setBuffer:out offset:16 atIndex:5];
            [enc setBuffer:out offset:0 atIndex:6];

            const std::uint32_t align = std::uint32_t((x_off & 15u) / (doubles ? 8u : 4u));
            const ForestQueryParams qp{
                std::uint32_t(rows), plan->n_features, plan->n_trees, plan->n_classes,
                std::uint32_t(mode), width, std::uint32_t(finite), align,
            };
            [enc setBytes:&qp length:sizeof(qp) atIndex:7];
            constexpr unsigned threads = 128u;
            [enc dispatchThreadgroups:MTLSizeMake((std::size_t(rows) + threads - 1u) / threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            wait_for_forest_command(cmd, "Metal forest query failed");

            valid = (*static_cast<std::uint32_t*>(out.contents) == 0u);
            if (valid && mode == 0) {
                // Divide like the CPU predictor. A rounded reciprocal can break ties.
                const std::size_t count = std::size_t(rows) * std::size_t(plan->n_classes);
                auto* f2 = reinterpret_cast<const Float2*>(static_cast<char*>(out.contents) + 16);
                auto* d64 = reinterpret_cast<double*>(static_cast<char*>(out.contents) + 16);
                for (std::size_t i = 0; i < count; ++i) {
                    const Float2 v = f2[i];
                    d64[i] = (double(v.x) + double(v.y)) / double(plan->n_trees);
                }
            }
        } catch (...) {
            error = std::current_exception();
        }
    }
    Py_END_ALLOW_THREADS

    if (error) return raise_exception(error);
    if (!valid) Py_RETURN_NONE;

    auto* obj = PyObject_New(OutputObj, &output_type);
    if (!obj) return nullptr;
    obj->owner = (void*)CFBridgingRetain(out);
    obj->data = static_cast<char*>(out.contents) + 16;
    obj->length = Py_ssize_t(result_size);
    PyObject* view = PyMemoryView_FromObject(reinterpret_cast<PyObject*>(obj));
    Py_DECREF(obj);
    return view;
}

PyMethodDef methods[] = {
    {"ready", ready, METH_NOARGS, "Whether Metal forest pipelines are initialized."},
    {"prepare", prepare, METH_NOARGS, "Start asynchronous Metal forest pipeline initialization."},
    {"fit_forest", fit_forest, METH_VARARGS,
     "Build an exact dense Gini Random Forest with Metal histogram coalescing."},
    {"prepare_query", prepare_query, METH_VARARGS,
     "Upload compact flat BFS forest query buffers to Metal shared memory."},
    {"predict_forest", predict_forest, METH_VARARGS,
     "Validate coordinates and traverse all trees on Metal for predict, predict_proba, or apply."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_forest_metal", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__forest_metal() {
    output_type.tp_name = "mlxlearn._kernels._forest_metal.Buffer";
    output_type.tp_basicsize = sizeof(OutputObj);
    output_type.tp_dealloc = destroy_output;
    output_type.tp_as_buffer = &output_buffer_api;
    output_type.tp_flags = Py_TPFLAGS_DEFAULT;
    if (PyType_Ready(&output_type) < 0) return nullptr;
    return PyModule_Create(&module);
}
