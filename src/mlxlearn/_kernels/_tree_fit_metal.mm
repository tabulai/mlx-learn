// Hybrid exact CART on Apple Silicon. Presorts and scores the root on CPU
// while Metal initializes asynchronously (loading precompiled GPU pipelines
// via MTLBinaryArchive when embedded), then runs heterogeneous parallel wave
// BFS with single-pass fused Metal frontier kernels (SIMD-group and
// threadgroup tiers), inline label packing, bitpacked binary columns,
// O(1) exact float64 certification, and exact mini-BFS tie re-entry.
#include "_tree_builder.h"
#include "_tree_fit_shaders.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cerrno>
#include <future>
#include <mutex>
#include <string>
#include <unistd.h>

#ifdef MLX_TREE_EMBEDDED_LIBRARY
#include "_tree_metallib.h"
#endif

PyObject* mlx_tree_hist_fit(PyObject*, PyObject*);
PyObject* mlx_tree_hist_ready(PyObject*, PyObject*);
PyObject* mlx_tree_hist_prepare(PyObject*, PyObject*);

// Both splitters share device discovery. Loading this extension alone does
// not touch Metal. A missing GPU is the only setup failure eligible for CPU fallback.
id<MTLDevice> mlx_tree_metal_device() {
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device;
}

namespace {
#ifdef MLX_TREE_EMBEDDED_LIBRARY
id<MTLLibrary> embedded_tree_library(id<MTLDevice> device) {
    static id<MTLLibrary> embedded = [&]() -> id<MTLLibrary> {
        const std::size_t lib_size = sizeof(tree_metallib) - 1;
        if (lib_size < 4) return nil;
        return [device newLibraryWithData:
            dispatch_data_create(tree_metallib, lib_size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT)
            error:nullptr];
    }();
    return embedded;
}

id<MTLBinaryArchive> materialize_embedded_archive(id<MTLDevice> device, std::string& archive_path) {
    const std::size_t lib_size = sizeof(tree_metallib) - 1;
    // Plain single-slice AIR starts with "MTLB"; universal metal-lipo archives carry
    // precompiled Apple Silicon GPU pipelines activated via MTLBinaryArchive.
    if (lib_size < 4 || std::memcmp(tree_metallib, "MTLB", 4) == 0) return nil;
    NSString* tmp_dir = NSTemporaryDirectory();
    if (!tmp_dir) return nil;
    std::string tmpl(tmp_dir.fileSystemRepresentation);
    if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
    tmpl += "mlx_tree_fit_XXXXXX.metallib";
    const int fd = mkstemps(tmpl.data(), 9);
    if (fd < 0) return nil;
    archive_path = tmpl;
    std::size_t written = 0;
    while (written < lib_size) {
        const ssize_t nw = write(fd, tree_metallib + written, lib_size - written);
        if (nw <= 0) {
            if (nw < 0 && errno == EINTR) continue;
            break;
        }
        written += std::size_t(nw);
    }
    if (close(fd) != 0 || written != lib_size) return nil;
    MTLBinaryArchiveDescriptor* desc = [MTLBinaryArchiveDescriptor new];
    desc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];
    return [device newBinaryArchiveWithDescriptor:desc error:nil];
}
#endif
std::atomic<pid_t> metal_owner_process{0};
}  // namespace

// Shared process-ownership check so both continuous and histogram Metal paths
// can reject fork-inherited Metal initialization consistently.
bool mlx_tree_check_process() {
    const pid_t pid = getpid();
    pid_t expected = 0;
    if (!metal_owner_process.compare_exchange_strong(expected, pid, std::memory_order_relaxed) &&
        expected != pid) {
        PyErr_SetString(PyExc_RuntimeError, "DecisionTreeClassifier inherited Metal training after fork. "
                                            "Use multiprocessing's 'spawn' start method for this operation.");
        return false;
    }
    return true;
}

id<MTLLibrary> mlx_tree_library(id<MTLDevice> device, const char* source) {
#ifdef MLX_TREE_EMBEDDED_LIBRARY
    // Wheels built with the Metal toolchain carry platform-portable AIR (and
    // Apple Silicon GPU binary slices). Source-only builds and older/newer
    // drivers unable to decode that AIR fall back to runtime MSL.
    if (auto embedded = embedded_tree_library(device)) return embedded;
#endif
    NSError* error = nil;
    auto options = [MTLCompileOptions new];
    options.fastMathEnabled = NO;
    auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
    if (!library) throw std::runtime_error(error.localizedDescription.UTF8String ?: "Metal tree library unavailable");
    return library;
}

namespace {
using namespace mlx_tree;
constexpr unsigned max_classes = 16;
constexpr int simd_max_size = 2048;
constexpr int tg_max_size_bin = 28672;
constexpr int tg_max_size_four = 16384;
constexpr int tg_max_size_many = 6144;
constexpr std::size_t tg_min_cols = 576u;
constexpr int small_subtree_limit = 1024;
constexpr int tiny_direct_limit = 16;
constexpr int min_wave_size = 8;
constexpr int max_wave_steps = 48;
constexpr int mini_bfs_min_parent = 128;
constexpr int mini_bfs_min_child = 16;

// Initial conservative GPU share on the first offloaded wave (absorbs cold GPU
// DVFS wakeup behind CPU work); subsequent waves balance via exact throughput
// feedback from cmd.GPUEndTime - cmd.GPUStartTime.
constexpr double init_gpu_frac_bin = 0.48;
constexpr double init_gpu_frac_mc = 0.55;
constexpr double init_gpu_frac_mixed = 0.45;
constexpr double gpu_launch_overhead_ms = 0.18;

// Cap cached shared Metal workspaces across warm fits to eliminate repeated
// page faults and GPU IOMMU page-table mapping/unmapping.
constexpr std::size_t max_pool_entries = 2u;
constexpr std::size_t max_pool_bytes = 256u * 1024u * 1024u;

struct NoDevice {};

struct FitPipelines {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> simd_cached[3] = {nil, nil, nil};
    id<MTLComputePipelineState> tg_cached[3] = {nil, nil, nil};

    static int bucket(int classes) noexcept {
        if (classes == 2) return 0;
        if (classes <= 4) return 1;
        return 2;
    }

    static NSString* simd_name(int b) noexcept {
        return b == 0 ? @"frontier_simd_binary" : (b == 1 ? @"frontier_simd_four" : @"frontier_simd_other");
    }
    static NSString* tg_name(int b) noexcept {
        return b == 0 ? @"frontier_tg_binary" : (b == 1 ? @"frontier_tg_four" : @"frontier_tg_other");
    }

    id<MTLComputePipelineState> build_pipeline(NSString* name, id<MTLBinaryArchive> archive) const {
        NSError* error = nil;
        auto fn = [library newFunctionWithName:name];
        if (!fn) throw std::runtime_error("Metal tree kernel absent from library");
        id<MTLComputePipelineState> state = nil;
        if (archive) {
            MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            desc.binaryArchives = @[archive];
            state = [device newComputePipelineStateWithDescriptor:desc
                                                          options:MTLPipelineOptionNone
                                                       reflection:nil
                                                            error:nil];
        }
        if (!state) {
            state = [device newComputePipelineStateWithFunction:fn error:&error];
        }
        if (!state) throw std::runtime_error(error.localizedDescription.UTF8String ?: "Metal tree pipeline unavailable");
        if (state.threadExecutionWidth != 32) throw std::runtime_error("unsupported Metal SIMD group width");
        return state;
    }

    explicit FitPipelines(id<MTLDevice> gpu) : device(gpu) {
        queue = [device newCommandQueue];
        if (!queue) throw std::runtime_error("Metal tree command queue unavailable");
        library = mlx_tree_library(device, tree_fit_msl);
#ifdef MLX_TREE_EMBEDDED_LIBRARY
        // When a universal binary archive is embedded, load all 6 pipelines in
        // one ~1 ms pass while the temporary 0600 archive file exists, then unlink.
        if (library == embedded_tree_library(device)) {
            std::string archive_path;
            struct UnlinkGuard {
                std::string* path;
                ~UnlinkGuard() {
                    if (path && !path->empty()) unlink(path->c_str());
                }
            } unlink_guard{&archive_path};
            if (id<MTLBinaryArchive> archive = materialize_embedded_archive(device, archive_path)) {
                for (int b = 0; b < 3; ++b) {
                    simd_cached[b] = build_pipeline(simd_name(b), archive);
                    tg_cached[b] = build_pipeline(tg_name(b), archive);
                }
            }
        }
#endif
    }

    // Lazy fallback when running from portable AIR or runtime MSL without a
    // binary archive: compile only the class specialization actually dispatched.
    id<MTLComputePipelineState> frontier_simd(int classes) const {
        const int b = bucket(classes);
        if (simd_cached[b]) return simd_cached[b];
        if (b == 0) {
            static id<MTLComputePipelineState> p = build_pipeline(simd_name(0), nil);
            return p;
        }
        if (b == 1) {
            static id<MTLComputePipelineState> p = build_pipeline(simd_name(1), nil);
            return p;
        }
        static id<MTLComputePipelineState> p = build_pipeline(simd_name(2), nil);
        return p;
    }

    id<MTLComputePipelineState> frontier_tg(int classes) const {
        const int b = bucket(classes);
        if (tg_cached[b]) return tg_cached[b];
        if (b == 0) {
            static id<MTLComputePipelineState> p = build_pipeline(tg_name(0), nil);
            return p;
        }
        if (b == 1) {
            static id<MTLComputePipelineState> p = build_pipeline(tg_name(1), nil);
            return p;
        }
        static id<MTLComputePipelineState> p = build_pipeline(tg_name(2), nil);
        return p;
    }
};

std::atomic<bool> split_ready{false};

bool check_split_process() { return mlx_tree_check_process(); }

using RootStartup = std::shared_future<FitPipelines*>;
struct ReleaseStartup {
    void operator()(RootStartup* startup) const {
        // Only the parent can join its worker. A raw-forked child that exits
        // normally must also avoid waiting for the disappeared thread.
        if (getpid() == metal_owner_process.load(std::memory_order_relaxed)) delete startup;
    }
};

const RootStartup& prepare_pipelines() {
    static const std::unique_ptr<RootStartup, ReleaseStartup> future{
        new RootStartup(std::async(std::launch::async, []() -> FitPipelines* {
            @autoreleasepool {
                auto device = mlx_tree_metal_device();
                if (!device) return nullptr;
                static FitPipelines result(device);
                split_ready.store(true, std::memory_order_release);
                return &result;
            }
        }).share())};
    return *future;
}

struct Family {
    std::uint32_t base;
    std::uint32_t left;
    std::uint32_t right;
    std::uint32_t flags;  // bit 0: activeL, bit 1: activeR, bit 2: writeL, bit 3: writeR
    std::uint32_t total_left[max_classes];
    std::uint32_t total_right[max_classes];
};
static_assert(sizeof(Family) == (4 + 2 * max_classes) * sizeof(std::uint32_t));

struct ColTask {
    std::uint32_t family;
    std::uint32_t slot;
};
static_assert(sizeof(ColTask) == 8);

struct FrontierConfig {
    std::uint32_t stride;
    std::uint32_t classes;
    std::uint32_t minleaf;
    std::uint32_t shift;
    std::uint32_t row_mask;
    std::uint32_t num_cols;
    std::uint32_t out_offset;
    std::uint32_t pad;
};
static_assert(sizeof(FrontierConfig) == 32);

struct BestCut {
    std::uint32_t cut;
    std::uint32_t flags;  // bit 0: ambiguous
    float v_lo;
    float v_hi;
};
static_assert(sizeof(BestCut) == 16);

struct Float2 {
    float x, y;
};
static_assert(sizeof(Float2) == 8);

// Reusable shared Metal buffer workspace. Heap-allocated pool singleton is
// intentionally never destroyed at exit to avoid Metal shutdown-order races.
struct MetalWorkspace {
    id<MTLDevice> device = nil;
    id<MTLBuffer> banks[2] = {nil, nil};
    id<MTLBuffer> route = nil;
    id<MTLBuffer> labels_buf = nil;
    id<MTLBuffer> families_buf = nil;
    id<MTLBuffer> simd_tasks_buf = nil;
    id<MTLBuffer> tg_tasks_buf = nil;
    id<MTLBuffer> frontier_scores_buf = nil;
    id<MTLBuffer> frontier_best_buf = nil;
    id<MTLBuffer> frontier_counts_buf = nil;
    RawVector<Index> row_ids[2];
    RawVector<Index> row_map;

    std::size_t approx_bytes() const noexcept {
        auto len = [](id<MTLBuffer> b) -> std::size_t { return b ? std::size_t(b.length) : 0u; };
        return len(banks[0]) + len(banks[1]) + len(route) + len(labels_buf) +
               len(families_buf) + len(simd_tasks_buf) + len(tg_tasks_buf) +
               len(frontier_scores_buf) + len(frontier_best_buf) + len(frontier_counts_buf) +
               (row_ids[0].size() + row_ids[1].size() + row_map.size()) * sizeof(Index);
    }
};

class WorkspacePool {
    std::mutex mu;
    std::vector<std::unique_ptr<MetalWorkspace>> items;
    std::size_t total_bytes = 0;

public:
    std::unique_ptr<MetalWorkspace> acquire(id<MTLDevice> dev, std::size_t want_bank_bytes) {
        std::lock_guard<std::mutex> lock(mu);
        int best = -1;
        std::size_t best_len = SIZE_MAX;
        for (int i = int(items.size()) - 1; i >= 0; --i) {
            auto& ws = items[std::size_t(i)];
            if (ws->device != dev) continue;
            const std::size_t bl = ws->banks[0] ? std::size_t(ws->banks[0].length) : 0u;
            if (want_bank_bytes > 0 && bl >= want_bank_bytes &&
                bl <= std::max<std::size_t>(want_bank_bytes * 4u, 64u * 1024u * 1024u)) {
                if (bl < best_len) {
                    best = i;
                    best_len = bl;
                }
            }
        }
        if (best < 0 && !items.empty()) {
            for (int i = int(items.size()) - 1; i >= 0; --i) {
                if (items[std::size_t(i)]->device == dev) {
                    best = i;
                    break;
                }
            }
        }
        if (best < 0) return std::make_unique<MetalWorkspace>();
        auto ws = std::move(items[std::size_t(best)]);
        items.erase(items.begin() + best);
        total_bytes -= ws->approx_bytes();
        return ws;
    }

    void release(std::unique_ptr<MetalWorkspace> ws) {
        if (!ws || !ws->device) return;
        const std::size_t bytes = ws->approx_bytes();
        if (bytes == 0 || bytes > max_pool_bytes) return;
        std::vector<std::unique_ptr<MetalWorkspace>> evicted;
        {
            std::lock_guard<std::mutex> lock(mu);
            while (!items.empty() &&
                   (items.size() >= max_pool_entries || total_bytes + bytes > max_pool_bytes)) {
                total_bytes -= items.front()->approx_bytes();
                evicted.push_back(std::move(items.front()));
                items.erase(items.begin());
            }
            total_bytes += bytes;
            items.push_back(std::move(ws));
        }
    }
};

WorkspacePool& workspace_pool() {
    static auto* pool = new WorkspacePool();
    return *pool;
}

class MetalTraining {
    FitPipelines* ps = nullptr;
    const float* x;
    std::vector<Index> host_labels;
    const int n, d, k, max_depth, min_split, min_leaf;
    unsigned seed;
    const double min_gain;
    const int workers;
    LabelPacking packing;
    BinaryColumns bin_cols;
    int col_stride = 0;
    std::vector<int> order, constants;

    std::unique_ptr<MetalWorkspace> ws;
    id<MTLBuffer> banks[2] = {nil, nil};
    id<MTLBuffer> labels_buf = nil;
    id<MTLBuffer> route = nil;
    id<MTLBuffer> families_buf = nil;
    id<MTLBuffer> simd_tasks_buf = nil;
    id<MTLBuffer> tg_tasks_buf = nil;
    id<MTLBuffer> frontier_scores_buf = nil;
    id<MTLBuffer> frontier_best_buf = nil;
    id<MTLBuffer> frontier_counts_buf = nil;
    Entry* first_bank = nullptr;
    Entry* second_bank = nullptr;
    unsigned char* route_data = nullptr;
    bool gpu_failed = false;

    RawVector<Index> row_ids[2];
    RawVector<Index> row_map;

    struct BinState {
        std::vector<Index> ones;
        std::vector<std::uint64_t> mask;
    };
    struct SavedSplit {
        int feature = -1;
        double threshold = 0.;
        std::vector<Index> left_total;
    };
    struct NoWriteScratch {
        bool enabled = false;
        std::vector<double> thresh;
        std::vector<Index> left0;
        std::vector<Index> left_counts;
    };
    struct WaveJob {
        int parent_id;
        int left_id;
        int right_id;
        int feat;
        int cut;
        int parent_size;
        int parent_begin;
        int parent_bin_id;
        bool win_is_bin;
        bool active_l;
        bool active_r;
        int cont_off;
        int cont_len;
        int gpu_fam_idx;
        int gpu_out_off;
        int gpu_out_len;
        NoWriteScratch l_nw;
        NoWriteScratch r_nw;
    };

    struct HostSlice {
        int job_idx;
        int feat_begin;
        int feat_end;
    };
    struct BatchRange {
        int begin, end;
    };
    struct SmallTask {
        int begin, size, depth, known_constants, parent;
        bool left_child;
        int cand_slot;  // -1 if leaf
        std::int64_t squares;
        Index total[max_classes];
    };

    std::vector<BinState> bin_states;
    std::vector<int> free_bin_ids;
    std::vector<std::vector<SavedSplit>> saved_splits;
    std::vector<int> free_saved_ids;

    // Reusable scratch across plan_wave and mini-BFS re-entries.
    std::vector<int> wv_next;
    std::vector<WaveJob> wv_jobs;
    std::vector<int> wv_active_cont;
    std::vector<int> wv_active_jobs;
    std::vector<int> wv_on_host;
    std::vector<int> wv_on_gpu;
    std::vector<int> wv_gpu_jobs;
    std::vector<int> wv_simd_jobs;
    std::vector<int> wv_tg_jobs;
    std::vector<int> wv_small_route;
    std::vector<ColTask> wv_simd_cols;
    std::vector<ColTask> wv_tg_cols;
    std::vector<HostSlice> wv_host_slices;
    mutable std::vector<HostSlice> wv_slices;
    mutable std::vector<BatchRange> wv_batches;

    // Online per-wave throughput estimates (entries/ms) for adaptive CPU/GPU balancing.
    double ema_cpu_rate = 0.0;
    double ema_simd_rate = 0.0;
    double ema_tg_rate = 0.0;

    // Reusable zero-malloc arena for finish_small_subtree.
    std::vector<SmallTask> sub_stack;
    std::vector<Split> sub_cand_slab;
    std::vector<int> free_sub_cands;
    std::vector<Index> sub_local_labels;

    int alloc_sub_cand() {
        if (!free_sub_cands.empty()) {
            const int s = free_sub_cands.back();
            free_sub_cands.pop_back();
            return s;
        }
        const int s = int(sub_cand_slab.size() / std::size_t(d));
        sub_cand_slab.resize(std::size_t(s + 1) * std::size_t(d));
        return s;
    }

    void release_sub_cand(int& s) {
        if (s >= 0) {
            free_sub_cands.push_back(s);
            s = -1;
        }
    }

    static int select_feature_raw(const Split* __restrict candidates, int& known,
                                  std::vector<int>& order, std::vector<int>& constants,
                                  unsigned& seed) noexcept {
        const int features = int(order.size());
        int limit = features, fixed = known, drawn = 0;
        int best = -1;
        double score = -std::numeric_limits<double>::infinity();
        while (limit > fixed) {
            if (seed == 0) seed = 1;
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            int j = drawn + int((seed & 0x7fffffffU) % (limit - fixed + known - drawn));
            if (j < known) {
                std::swap(order[drawn++], order[j]);
                continue;
            }
            j += fixed - known;
            const int f = order[j];
            if (candidates[f].cut < 0) {
                std::swap(order[fixed++], order[j]);
            } else {
                std::swap(order[--limit], order[j]);
                if (candidates[f].score > score) {
                    score = candidates[f].score;
                    best = f;
                }
            }
        }
        std::copy_n(constants.begin(), known, order.begin());
        std::copy(order.begin() + known, order.begin() + fixed, constants.begin() + known);
        known = fixed;
        return best;
    }

    void score_split_raw(Split& out, int size, const Index* total, std::int64_t squares,
                         const Entry* entries, const Index* y_ptr) const noexcept {
        if (is_constant(entries, size)) {
            out = Split{};
            out.cut = -1;
        } else if (packing.enabled) {
            if (k == 2)
                out = packed_binary_best_threshold(entries, size, total, min_leaf, packing.shift);
            else
                out = packed_best_threshold(entries, size, k, total, squares, min_leaf, packing.shift);
        } else if (k == 2) {
            out = binary_best_threshold(entries, size, y_ptr, total, min_leaf);
        } else {
            out = divfree_best_threshold(entries, size, y_ptr, k, total, squares, min_leaf);
        }
    }

    int append_small_node(const SmallTask& t) {
        if (nodes.size() >= std::size_t(INT32_MAX)) throw std::bad_alloc();
        const int node = int(nodes.size());
        if (t.parent >= 0)
            (t.left_child ? nodes[std::size_t(t.parent)].left : nodes[std::size_t(t.parent)].right) = node;
        depth = std::max(depth, t.depth);
        counts.insert(counts.end(), t.total, t.total + k);
        nodes.push_back({-1, -1, -2, t.size, -2., gini(t.squares, t.size)});
        return node;
    }

    bool prepare_small_task(SmallTask& t) {
        std::int64_t sq = 0;
        for (int c = 0; c < k; ++c) sq += std::int64_t(t.total[c]) * t.total[c];
        t.squares = sq;
        if (t.depth < max_depth && t.size >= min_split && t.size / 2 >= min_leaf &&
            gini(sq, t.size) > eps) {
            t.cand_slot = alloc_sub_cand();
            return true;
        }
        t.cand_slot = -1;
        return false;
    }

    static void partition_small_entries(const Entry* __restrict in, int size,
                                        const unsigned char* __restrict rptr,
                                        std::uint32_t mask,
                                        bool la, Entry* __restrict ol,
                                        bool ra, Entry* __restrict or_) noexcept {
        if (size <= 64) {
            if (la && ra) {
                Entry bl_buf[64], br_buf[64];
                int bl = 0, br = 0;
                for (int i = 0; i < size; ++i) {
                    const Entry e = in[i];
                    const unsigned g = rptr[std::uint32_t(e.row) & mask];
                    bl_buf[bl] = e;
                    br_buf[br] = e;
                    bl += int(g);
                    br += int(1u - g);
                }
                if (bl < 24) { for (int i = 0; i < bl; ++i) ol[i] = bl_buf[i]; }
                else std::memcpy(ol, bl_buf, std::size_t(bl) * sizeof(Entry));
                if (br < 24) { for (int i = 0; i < br; ++i) or_[i] = br_buf[i]; }
                else std::memcpy(or_, br_buf, std::size_t(br) * sizeof(Entry));
            } else if (la) {
                Entry buf[64];
                int b = 0;
                for (int i = 0; i < size; ++i) {
                    const Entry e = in[i];
                    const unsigned g = rptr[std::uint32_t(e.row) & mask];
                    buf[b] = e;
                    b += int(g);
                }
                if (b < 24) { for (int i = 0; i < b; ++i) ol[i] = buf[i]; }
                else std::memcpy(ol, buf, std::size_t(b) * sizeof(Entry));
            } else if (ra) {
                Entry buf[64];
                int b = 0;
                for (int i = 0; i < size; ++i) {
                    const Entry e = in[i];
                    const unsigned g = rptr[std::uint32_t(e.row) & mask];
                    buf[b] = e;
                    b += int(1u - g);
                }
                if (b < 24) { for (int i = 0; i < b; ++i) or_[i] = buf[i]; }
                else std::memcpy(or_, buf, std::size_t(b) * sizeof(Entry));
            }
            return;
        }
        if (la && ra) partition_branchless(in, size, rptr, mask, ol, or_);
        else if (la) partition_branchless_single<true>(in, size, rptr, mask, ol);
        else if (ra) partition_branchless_single<false>(in, size, rptr, mask, or_);
    }

    id<MTLBuffer> buffer(std::size_t bytes, const void* init = nullptr) {
        if (!bytes || bytes > ps->device.maxBufferLength) throw std::bad_alloc();
        id<MTLBuffer> b = init
            ? [ps->device newBufferWithBytes:init length:bytes options:MTLResourceStorageModeShared]
            : [ps->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) throw std::bad_alloc();
        return b;
    }

    void reserve_buffer(id<MTLBuffer> __strong& storage, std::size_t bytes) {
        if (bytes == 0) return;
        if (!storage || storage.length < bytes) storage = buffer(bytes);
    }

    using PageBuffer = std::unique_ptr<void, decltype(&std::free)>;
    static PageBuffer host_pages(std::size_t bytes) {
        void* ptr = nullptr;
        if (posix_memalign(&ptr, getpagesize(), bytes)) throw std::bad_alloc();
        return PageBuffer(ptr, &std::free);
    }

    id<MTLBuffer> adopt_pages(PageBuffer& pages, std::size_t bytes, bool contains_sorted) {
        if (bytes > ps->device.maxBufferLength) throw std::bad_alloc();
        auto bank = [ps->device newBufferWithBytesNoCopy:pages.get() length:bytes
                                                 options:MTLResourceStorageModeShared
                                             deallocator:^(void* ptr, NSUInteger) { std::free(ptr); }];
        if (!bank) return buffer(bytes, contains_sorted ? pages.get() : nullptr);
        pages.release();
        return bank;
    }

    void attach_banks(PageBuffer& first, PageBuffer& second, std::size_t bytes, bool sorted_data) {
        if (!ps) throw NoDevice{};
        banks[0] = adopt_pages(first, bytes, sorted_data);
        banks[1] = adopt_pages(second, bytes, false);
        first_bank = static_cast<Entry*>(banks[0].contents);
        second_bank = static_cast<Entry*>(banks[1].contents);
    }

    // Two-sided conservative float32 cutoff for centered proxy
    // S(p) = sum_c (n * L_c - p * T_c)^2 / (p * (n - p)) (halved for k == 2).
    // Relative term covers float32 conversion, squaring, up to K FMAs and
    // division; absolute term covers float64 cancellation in canonical Gini.
    static double score_cutoff(float maximum, int classes, int size) noexcept {
        const double rel = 8.0 * double(classes + 4) *
                           double(std::numeric_limits<float>::epsilon()) * double(maximum);
        const double abs_err = 128.0 * eps * double(size) * double(size);
        return double(maximum) - (rel + abs_err);
    }

    static bool is_constant(const Entry* data, int size) noexcept {
        return data[size - 1].value <= data[0].value + feature_tolerance;
    }

    int alloc_bin() {
        if (!free_bin_ids.empty()) {
            const int id = free_bin_ids.back();
            free_bin_ids.pop_back();
            return id;
        }
        const int id = int(bin_states.size());
        bin_states.emplace_back();
        return id;
    }

    void release_bin(int& id) {
        if (id >= 0) {
            auto& st = bin_states[std::size_t(id)];
            std::vector<Index>().swap(st.ones);
            std::vector<std::uint64_t>().swap(st.mask);
            free_bin_ids.push_back(id);
            id = -1;
        }
    }

    int alloc_saved() {
        if (!free_saved_ids.empty()) {
            const int id = free_saved_ids.back();
            free_saved_ids.pop_back();
            return id;
        }
        const int id = int(saved_splits.size());
        saved_splits.emplace_back();
        return id;
    }

    void release_saved(int& id) {
        if (id >= 0) {
            std::vector<SavedSplit>().swap(saved_splits[std::size_t(id)]);
            free_saved_ids.push_back(id);
            id = -1;
        }
    }

    void init_nowrite(NoWriteScratch& nw) const {
        nw.enabled = true;
        nw.thresh.resize(std::size_t(d));
        if (k == 2) nw.left0.resize(std::size_t(d));
        else nw.left_counts.resize(std::size_t(d) * std::size_t(k));
    }

    bool allow_nowrite(std::size_t n_children) const noexcept {
        if (k == 2) return n_children * std::size_t(d) * 12u <= 16u * 1024u * 1024u;
        const std::size_t per_child =
            std::size_t(d) * (sizeof(double) + std::size_t(k) * sizeof(Index));
        return std::size_t(d) * std::size_t(k) <= 4096u &&
               n_children * per_child <= 16u * 1024u * 1024u;
    }

    void finalize_nowrite(Task& child, const NoWriteScratch& nw, const Index* bin_ones) {
        double max_score = -std::numeric_limits<double>::infinity();
        for (int f = 0; f < d; ++f) {
            const double s = child.candidates[std::size_t(f)].score;
            if (s > max_score) max_score = s;
        }
        const int slot = alloc_saved();
        auto& out = saved_splits[std::size_t(slot)];
        out.clear();
        if (max_score > -std::numeric_limits<double>::infinity()) {
            const std::size_t nb = std::size_t(bin_cols.n_bin);
            for (int f = 0; f < d; ++f) {
                const Split& sp = child.candidates[std::size_t(f)];
                if (sp.cut < 0 || sp.score != max_score) continue;
                SavedSplit ss;
                ss.feature = f;
                ss.left_total.resize(std::size_t(k));
                if (bin_cols.is_binary(f)) {
                    const int b = bin_cols.feat_to_bin[std::size_t(f)];
                    ss.threshold = 0.5;
                    for (int c = 0; c < k; ++c)
                        ss.left_total[std::size_t(c)] =
                            child.total[std::size_t(c)] - bin_ones[std::size_t(c) * nb + std::size_t(b)];
                } else {
                    ss.threshold = nw.thresh[std::size_t(f)];
                    if (k == 2) {
                        const Index l0 = nw.left0[std::size_t(f)];
                        ss.left_total[0] = l0;
                        ss.left_total[1] = sp.cut - l0;
                    } else {
                        const Index* src_c = nw.left_counts.data() + std::size_t(f) * std::size_t(k);
                        std::copy_n(src_c, k, ss.left_total.data());
                    }
                }
                out.push_back(std::move(ss));
            }
        }
        child.saved_id = slot;
        release_bin(child.bin_id);
    }

    int append_node(const Task& t) {
        if (nodes.size() >= std::size_t(INT32_MAX)) throw std::bad_alloc();
        const int node = int(nodes.size());
        if (t.parent >= 0)
            (t.left_child ? nodes[std::size_t(t.parent)].left : nodes[std::size_t(t.parent)].right) = node;
        depth = std::max(depth, t.depth);
        counts.insert(counts.end(), t.total.begin(), t.total.end());
        nodes.push_back({-1, -1, -2, t.size, -2., gini(t.squares, t.size)});
        return node;
    }

    void score_feature(Task& task, int feature, const Entry* entries, const Index* y_ptr) const {
        score_split_raw(task.candidates[std::size_t(feature)], task.size, task.total.data(),
                        task.squares, entries, y_ptr);
    }

    // Stream-certify a single child side from parent `in` without touching dst
    // (rare fallback when a GPU-scored last-active-level column is ambiguous).
    void stream_score_single_side(const Entry* __restrict in, int parent_size,
                                  const unsigned char* __restrict goes_left,
                                  const Index* __restrict y_ptr,
                                  bool keep_left, int orig_f,
                                  Task& child, NoWriteScratch& nw) const {
        const std::uint32_t mask = packing.row_mask;
        auto feed_side = [&](auto& scorer) {
            constexpr int cap = 256;
            Entry buf[cap];
            for (int i = 0; i < parent_size; i += cap) {
                const int cnt = std::min(cap, parent_size - i);
                int b = 0;
                for (int j = 0; j < cnt; ++j) {
                    const Entry e = in[i + j];
                    const unsigned g = goes_left[std::uint32_t(e.row) & mask];
                    buf[b] = e;
                    b += int(keep_left ? g : (1u - g));
                }
                if (b) scorer.feed(buf, b);
            }
            scorer.finish();
        };
        auto run_multi = [&](auto tag_maxk, auto tag_packed) {
            constexpr int MaxK = decltype(tag_maxk)::value;
            constexpr bool Packed = decltype(tag_packed)::value;
            MultiStreamScorer<MaxK, Packed> sc;
            sc.init(child.size, k, child.total.data(), child.squares, min_leaf, packing.shift, y_ptr,
                    nw.left_counts.data() + std::size_t(orig_f) * std::size_t(k));
            feed_side(sc);
            child.candidates[std::size_t(orig_f)] = sc.best;
            nw.thresh[std::size_t(orig_f)] = sc.best_thresh;
        };
        if (k == 2) {
            if (packing.enabled) {
                BinaryStreamScorer<true> sc;
                sc.init(child.size, child.total.data(), min_leaf, packing.shift, y_ptr);
                feed_side(sc);
                child.candidates[std::size_t(orig_f)] = sc.best;
                nw.thresh[std::size_t(orig_f)] = sc.best_thresh;
                nw.left0[std::size_t(orig_f)] = sc.best_left0;
            } else {
                BinaryStreamScorer<false> sc;
                sc.init(child.size, child.total.data(), min_leaf, 0u, y_ptr);
                feed_side(sc);
                child.candidates[std::size_t(orig_f)] = sc.best;
                nw.thresh[std::size_t(orig_f)] = sc.best_thresh;
                nw.left0[std::size_t(orig_f)] = sc.best_left0;
            }
        } else if (packing.enabled) {
            if (k <= 4) run_multi(std::integral_constant<int, 4>{}, std::true_type{});
            else if (k <= 8) run_multi(std::integral_constant<int, 8>{}, std::true_type{});
            else run_multi(std::integral_constant<int, 16>{}, std::true_type{});
        } else {
            if (k <= 4) run_multi(std::integral_constant<int, 4>{}, std::false_type{});
            else if (k <= 8) run_multi(std::integral_constant<int, 8>{}, std::false_type{});
            else run_multi(std::integral_constant<int, 16>{}, std::false_type{});
        }
    }

    void partition_and_score_column(const Entry* __restrict in, int parent_size,
                                    const unsigned char* __restrict rptr,
                                    const Index* __restrict y_ptr,
                                    int feature,
                                    Task& l, Entry* __restrict out_left, NoWriteScratch* l_nw,
                                    Task& r, Entry* __restrict out_right, NoWriteScratch* r_nw) const {
        const bool l_active = !l.candidates.empty();
        const bool r_active = !r.candidates.empty();
        const bool l_stream = l_active && l_nw && l_nw->enabled;
        const bool r_stream = r_active && r_nw && r_nw->enabled;
        const std::uint32_t mask = packing.row_mask;

        if (!l_stream && !r_stream) {
            if (l_active && r_active) {
                partition_branchless(in, parent_size, rptr, mask, out_left, out_right);
                score_feature(l, feature, out_left, y_ptr);
                score_feature(r, feature, out_right, y_ptr);
            } else if (l_active) {
                partition_branchless_single<true>(in, parent_size, rptr, mask, out_left);
                score_feature(l, feature, out_left, y_ptr);
            } else if (r_active) {
                partition_branchless_single<false>(in, parent_size, rptr, mask, out_right);
                score_feature(r, feature, out_right, y_ptr);
            }
            return;
        }

        auto run_stream = [&](auto& l_scorer, auto& r_scorer) {
            constexpr int cap = 256;
            Entry buf_l[cap];
            Entry buf_r[cap];
            int lp = 0, rp = 0;
            const bool write_l = l_active && !l_stream;
            const bool write_r = r_active && !r_stream;
            for (int i = 0; i < parent_size; i += cap) {
                const int cnt = std::min(cap, parent_size - i);
                int bl = 0, br = 0;
                for (int j = 0; j < cnt; ++j) {
                    const Entry e = in[i + j];
                    const unsigned g = rptr[std::uint32_t(e.row) & mask];
                    buf_l[bl] = e;
                    buf_r[br] = e;
                    bl += int(g);
                    br += int(1u - g);
                }
                if (bl) {
                    if (l_stream) l_scorer.feed(buf_l, bl);
                    else if (write_l) {
                        std::memcpy(out_left + lp, buf_l, std::size_t(bl) * sizeof(Entry));
                        lp += bl;
                    }
                }
                if (br) {
                    if (r_stream) r_scorer.feed(buf_r, br);
                    else if (write_r) {
                        std::memcpy(out_right + rp, buf_r, std::size_t(br) * sizeof(Entry));
                        rp += br;
                    }
                }
            }
            if (write_l) score_feature(l, feature, out_left, y_ptr);
            if (write_r) score_feature(r, feature, out_right, y_ptr);
        };

        auto dispatch_multi = [&](auto tag_maxk, auto tag_packed) {
            constexpr int MaxK = decltype(tag_maxk)::value;
            constexpr bool Packed = decltype(tag_packed)::value;
            MultiStreamScorer<MaxK, Packed> ls, rs;
            if (l_stream)
                ls.init(l.size, k, l.total.data(), l.squares, min_leaf, packing.shift, y_ptr,
                        l_nw->left_counts.data() + std::size_t(feature) * std::size_t(k));
            if (r_stream)
                rs.init(r.size, k, r.total.data(), r.squares, min_leaf, packing.shift, y_ptr,
                        r_nw->left_counts.data() + std::size_t(feature) * std::size_t(k));
            run_stream(ls, rs);
            if (l_stream) {
                ls.finish();
                l.candidates[std::size_t(feature)] = ls.best;
                l_nw->thresh[std::size_t(feature)] = ls.best_thresh;
            }
            if (r_stream) {
                rs.finish();
                r.candidates[std::size_t(feature)] = rs.best;
                r_nw->thresh[std::size_t(feature)] = rs.best_thresh;
            }
        };

        if (k == 2) {
            if (packing.enabled) {
                BinaryStreamScorer<true> ls, rs;
                if (l_stream) ls.init(l.size, l.total.data(), min_leaf, packing.shift, y_ptr);
                if (r_stream) rs.init(r.size, r.total.data(), min_leaf, packing.shift, y_ptr);
                run_stream(ls, rs);
                if (l_stream) {
                    ls.finish();
                    l.candidates[std::size_t(feature)] = ls.best;
                    l_nw->thresh[std::size_t(feature)] = ls.best_thresh;
                    l_nw->left0[std::size_t(feature)] = ls.best_left0;
                }
                if (r_stream) {
                    rs.finish();
                    r.candidates[std::size_t(feature)] = rs.best;
                    r_nw->thresh[std::size_t(feature)] = rs.best_thresh;
                    r_nw->left0[std::size_t(feature)] = rs.best_left0;
                }
            } else {
                BinaryStreamScorer<false> ls, rs;
                if (l_stream) ls.init(l.size, l.total.data(), min_leaf, 0u, y_ptr);
                if (r_stream) rs.init(r.size, r.total.data(), min_leaf, 0u, y_ptr);
                run_stream(ls, rs);
                if (l_stream) {
                    ls.finish();
                    l.candidates[std::size_t(feature)] = ls.best;
                    l_nw->thresh[std::size_t(feature)] = ls.best_thresh;
                    l_nw->left0[std::size_t(feature)] = ls.best_left0;
                }
                if (r_stream) {
                    rs.finish();
                    r.candidates[std::size_t(feature)] = rs.best;
                    r_nw->thresh[std::size_t(feature)] = rs.best_thresh;
                    r_nw->left0[std::size_t(feature)] = rs.best_left0;
                }
            }
        } else if (packing.enabled) {
            if (k <= 4) dispatch_multi(std::integral_constant<int, 4>{}, std::true_type{});
            else if (k <= 8) dispatch_multi(std::integral_constant<int, 8>{}, std::true_type{});
            else dispatch_multi(std::integral_constant<int, 16>{}, std::true_type{});
        } else {
            if (k <= 4) dispatch_multi(std::integral_constant<int, 4>{}, std::false_type{});
            else if (k <= 8) dispatch_multi(std::integral_constant<int, 8>{}, std::false_type{});
            else dispatch_multi(std::integral_constant<int, 16>{}, std::false_type{});
        }
    }

    void update_binary_children(int& parent_bid, int child_depth, Task& l, Task& r, int cnt_workers) {
        const bool l_act = !l.candidates.empty();
        const bool r_act = !r.candidates.empty();
        if (!l_act && !r_act) {
            release_bin(parent_bid);
            return;
        }
        const int n_bin = bin_cols.n_bin;
        const int wpr = bin_cols.words_per_row;
        const std::size_t cells = std::size_t(k) * std::size_t(n_bin);
        const bool left_small = (l.size <= r.size);
        Task& small = left_small ? l : r;
        Task& large = left_small ? r : l;
        const bool small_act = !small.candidates.empty();
        const bool large_act = !large.candidates.empty();

        auto p_ones = std::move(bin_states[std::size_t(parent_bid)].ones);
        auto p_mask = std::move(bin_states[std::size_t(parent_bid)].mask);
        release_bin(parent_bid);

        const Index* child_ids = row_ids[child_depth & 1].data();
        std::vector<Index> s_ones(cells);
        bin_cols.count_ones(child_ids + small.begin, small.size, host_labels.data(), packing,
                            k, s_ones.data(), cnt_workers, p_mask.data());

        if (large_act) {
            BinaryColumns::subtract_ones(p_ones.data(), s_ones.data(), n_bin, k);
            const int lbid = alloc_bin();
            auto& lst = bin_states[std::size_t(lbid)];
            lst.ones = std::move(p_ones);
            lst.mask.resize(std::size_t(wpr));
            bin_cols.score_all(large, k, lst.ones.data(), min_leaf, p_mask.data(), lst.mask.data());
            large.bin_id = lbid;
        }
        if (small_act) {
            const int sbid = alloc_bin();
            auto& sst = bin_states[std::size_t(sbid)];
            sst.ones = std::move(s_ones);
            sst.mask.resize(std::size_t(wpr));
            bin_cols.score_all(small, k, sst.ones.data(), min_leaf, p_mask.data(), sst.mask.data());
            small.bin_id = sbid;
        }
    }

    void update_binary_wave(std::deque<PlannedNode>& plan, std::vector<WaveJob>& jobs,
                            const std::vector<int>& active_jobs, int child_depth) {
        if (bin_cols.empty() || active_jobs.empty()) return;
        const int n_bin = bin_cols.n_bin;
        const Index* ids_out_bank = row_ids[child_depth & 1].data();
        if (active_jobs.size() == 1) {
            auto& j = jobs[std::size_t(active_jobs[0])];
            update_binary_children(j.parent_bin_id, child_depth,
                                   plan[std::size_t(j.left_id)].task,
                                   plan[std::size_t(j.right_id)].task, workers);
            return;
        }
        struct BinTask {
            int job_idx;
            int small_bid;
            int large_bid;
            bool left_small;
        };
        std::vector<BinTask> btasks;
        btasks.reserve(active_jobs.size());
        std::size_t total_small_rows = 0;
        const std::size_t cells = std::size_t(k) * std::size_t(n_bin);
        const int wpr = bin_cols.words_per_row;
        for (int ji : active_jobs) {
            auto& j = jobs[std::size_t(ji)];
            Task& l = plan[std::size_t(j.left_id)].task;
            Task& r = plan[std::size_t(j.right_id)].task;
            const bool left_small = (l.size <= r.size);
            Task& small = left_small ? l : r;
            Task& large = left_small ? r : l;
            if (int(active_jobs.size()) < workers && small.size >= 32768) {
                update_binary_children(j.parent_bin_id, child_depth, l, r, workers);
                continue;
            }
            const int sbid = !small.candidates.empty() ? alloc_bin() : -1;
            const int lbid = !large.candidates.empty() ? alloc_bin() : -1;
            small.bin_id = sbid;
            large.bin_id = lbid;
            btasks.push_back({ji, sbid, lbid, left_small});
            total_small_rows += std::size_t(small.size);
        }
        if (!btasks.empty()) {
            parallel_for(btasks.size(), workers, double(total_small_rows) * (4. + 2. * wpr),
                [&](std::size_t bi) {
                    const auto& bt = btasks[bi];
                    auto& j = jobs[std::size_t(bt.job_idx)];
                    Task& l = plan[std::size_t(j.left_id)].task;
                    Task& r = plan[std::size_t(j.right_id)].task;
                    Task& small = bt.left_small ? l : r;
                    Task& large = bt.left_small ? r : l;
                    auto& pst = bin_states[std::size_t(j.parent_bin_id)];
                    std::vector<Index> tmp_small;
                    Index* sptr = nullptr;
                    if (bt.small_bid >= 0) {
                        bin_states[std::size_t(bt.small_bid)].ones.resize(cells);
                        sptr = bin_states[std::size_t(bt.small_bid)].ones.data();
                    } else {
                        tmp_small.resize(cells);
                        sptr = tmp_small.data();
                    }
                    bin_cols.count_ones(ids_out_bank + small.begin, small.size,
                                        host_labels.data(), packing, k, sptr, 1, pst.mask.data());
                    if (bt.large_bid >= 0) {
                        auto& lst = bin_states[std::size_t(bt.large_bid)];
                        lst.ones = std::move(pst.ones);
                        BinaryColumns::subtract_ones(lst.ones.data(), sptr, n_bin, k);
                        lst.mask.resize(std::size_t(wpr));
                        bin_cols.score_all(large, k, lst.ones.data(), min_leaf,
                                           pst.mask.data(), lst.mask.data());
                    }
                    if (bt.small_bid >= 0) {
                        auto& sst = bin_states[std::size_t(bt.small_bid)];
                        sst.mask.resize(std::size_t(wpr));
                        bin_cols.score_all(small, k, sptr, min_leaf,
                                           pst.mask.data(), sst.mask.data());
                    }
                });
            for (const auto& bt : btasks) release_bin(jobs[std::size_t(bt.job_idx)].parent_bin_id);
        }
    }

    void prepare_root(Task& root) {
        @autoreleasepool {
            const auto& startup = prepare_pipelines();
            bin_cols.detect_and_pack(x, n, d, workers, k);
            const int n_bin = bin_cols.n_bin;
            const int n_cont = bin_cols.n_cont;
            col_stride = (n_bin > 0) ? n_cont : d;

            if (n_cont > 0) {
                const auto cont_entries = std::size_t(n) * std::size_t(n_cont);
                const auto page = std::size_t(getpagesize());
                const auto bytes = (cont_entries * sizeof(Entry) + page - 1) / page * page;
                // Large allocations must respect this device's buffer limit before
                // touching pages. For ordinary cold fits the presort+root-score
                // overlaps asynchronous Metal initialization.
                const bool attach_first = bytes > (std::size_t(1) << 28) ||
                    startup.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
                PageBuffer first(nullptr, &std::free), second(nullptr, &std::free);
                bool reused_banks = false;
                if (attach_first) {
                    ps = startup.get();
                    if (!ps) throw NoDevice{};
                    if (bytes > ps->device.maxBufferLength) throw std::bad_alloc();
                    ws = workspace_pool().acquire(ps->device, bytes);
                    ws->device = ps->device;
                    families_buf = ws->families_buf;
                    simd_tasks_buf = ws->simd_tasks_buf;
                    tg_tasks_buf = ws->tg_tasks_buf;
                    frontier_scores_buf = ws->frontier_scores_buf;
                    frontier_best_buf = ws->frontier_best_buf;
                    frontier_counts_buf = ws->frontier_counts_buf;
                    route = ws->route;
                    labels_buf = ws->labels_buf;
                    row_ids[0].swap(ws->row_ids[0]);
                    row_ids[1].swap(ws->row_ids[1]);
                    row_map.swap(ws->row_map);
                    if (ws->banks[0] && ws->banks[1] &&
                        std::size_t(ws->banks[0].length) >= bytes &&
                        std::size_t(ws->banks[1].length) >= bytes &&
                        std::size_t(ws->banks[0].length) <=
                            std::max<std::size_t>(bytes * 4u, 64u * 1024u * 1024u)) {
                        banks[0] = ws->banks[0];
                        banks[1] = ws->banks[1];
                        first_bank = static_cast<Entry*>(banks[0].contents);
                        second_bank = static_cast<Entry*>(banks[1].contents);
                        reused_banks = true;
                    } else {
                        ws->banks[0] = nil;
                        ws->banks[1] = nil;
                        first = host_pages(bytes);
                        second = host_pages(bytes);
                        attach_banks(first, second, bytes, false);
                    }
                } else {
                    first = host_pages(bytes);
                    second = host_pages(bytes);
                }
                Entry* sorted = static_cast<Entry*>(attach_first ? banks[0].contents : first.get());
                Entry* scratch = static_cast<Entry*>(attach_first ? banks[1].contents : second.get());
                (void)reused_banks;
                const Index* y_ptr = host_labels.data();

                if (n_bin == 0) {
                    if (d >= 32 && cont_entries >= (std::size_t(1) << 22)) {
                        transpose_blocked(x, n, d, sorted, workers);
                        parallel_for(std::size_t(d), workers, double(cont_entries) * 25.,
                            [&](std::size_t f) {
                                Entry* column = sorted + f * std::size_t(n);
                                sort_feature_values_packed(n, column, scratch + f * std::size_t(n),
                                                           y_ptr, packing,
                                                           [&](int row) { return column[row].value; });
                                score_feature(root, int(f), column, y_ptr);
                            });
                    } else {
                        parallel_for(std::size_t(d), workers, double(cont_entries) * 25.,
                            [&](std::size_t f) {
                                Entry* column = sorted + f * std::size_t(n);
                                sort_feature_values_packed(n, column, scratch + f * std::size_t(n),
                                                           y_ptr, packing,
                                                           [&](int row) {
                                                               return x[std::size_t(row) * std::size_t(d) + f];
                                                           });
                                score_feature(root, int(f), column, y_ptr);
                            });
                    }
                } else {
                    const int* c2f = bin_cols.cont_to_feat.data();
                    if (n_cont >= 32 && cont_entries >= (std::size_t(1) << 22)) {
                        constexpr std::size_t block_rows = 512;
                        const std::size_t nr = std::size_t(n);
                        const std::size_t nd = std::size_t(d);
                        parallel_for((nr + block_rows - 1) / block_rows, workers,
                                     double(cont_entries) * 8., [&](std::size_t block) {
                            const std::size_t begin = block * block_rows;
                            const std::size_t end = std::min(begin + block_rows, nr);
                            for (int c = 0; c < n_cont; ++c) {
                                const std::size_t orig_f = std::size_t(c2f[c]);
                                Entry* column = sorted + std::size_t(c) * nr;
                                for (std::size_t row = begin; row < end; ++row)
                                    column[row].value = x[row * nd + orig_f];
                            }
                        });
                        parallel_for(std::size_t(n_cont), workers, double(cont_entries) * 25.,
                            [&](std::size_t c) {
                                Entry* column = sorted + c * std::size_t(n);
                                sort_feature_values_packed(n, column, scratch + c * std::size_t(n),
                                                           y_ptr, packing,
                                                           [&](int row) { return column[row].value; });
                                score_feature(root, c2f[c], column, y_ptr);
                            });
                    } else {
                        parallel_for(std::size_t(n_cont), workers, double(cont_entries) * 25.,
                            [&](std::size_t c) {
                                const std::size_t orig_f = std::size_t(c2f[c]);
                                Entry* column = sorted + c * std::size_t(n);
                                sort_feature_values_packed(n, column, scratch + c * std::size_t(n),
                                                           y_ptr, packing,
                                                           [&](int row) {
                                                               return x[std::size_t(row) * std::size_t(d) + orig_f];
                                                           });
                                score_feature(root, int(orig_f), column, y_ptr);
                            });
                    }
                }

                if (!attach_first) {
                    ps = startup.get();
                    attach_banks(first, second, bytes, true);
                    ws = std::make_unique<MetalWorkspace>();
                    ws->device = ps->device;
                }
                reserve_buffer(route, std::size_t(n));
                route_data = static_cast<unsigned char*>(route.contents);
                if (!packing.enabled) {
                    const std::size_t lbytes = std::size_t(n) * sizeof(Index);
                    reserve_buffer(labels_buf, lbytes);
                    std::memcpy(labels_buf.contents, host_labels.data(), lbytes);
                }
            } else {
                ps = startup.get();
                if (!ps) throw NoDevice{};
            }

            if (n_bin > 0) {
                row_ids[0].resize(std::size_t(n));
                row_ids[1].resize(std::size_t(n));
                Index* ids0 = row_ids[0].data();
                constexpr int block = 16384;
                parallel_for(std::size_t((n + block - 1) / block), workers, double(n) * 1.5,
                    [&](std::size_t bi) {
                        const int begin = int(bi) * block;
                        const int end = std::min(begin + block, n);
                        if (packing.enabled) {
                            const unsigned shift = packing.shift;
                            for (int r = begin; r < end; ++r)
                                ids0[r] = static_cast<Index>(
                                    (std::uint32_t(host_labels[std::size_t(r)]) << shift) |
                                    std::uint32_t(r));
                        } else {
                            for (int r = begin; r < end; ++r) ids0[r] = r;
                        }
                    });
                const int bid = alloc_bin();
                auto& st = bin_states[std::size_t(bid)];
                st.ones.resize(std::size_t(k) * std::size_t(n_bin));
                st.mask.resize(std::size_t(bin_cols.words_per_row));
                bin_cols.count_ones(ids0, n, host_labels.data(), packing, k, st.ones.data(), workers);
                bin_cols.score_all(root, k, st.ones.data(), min_leaf, nullptr, st.mask.data());
                root.bin_id = bid;
            }
        }
    }

    id<MTLCommandBuffer> submit_frontier(const std::deque<PlannedNode>& plan,
                                         const std::vector<WaveJob>& jobs,
                                         const std::vector<int>& gpu_job_ids,
                                         const std::vector<ColTask>& simd_cols,
                                         const std::vector<ColTask>& tg_cols,
                                         int cur_depth) {
        const std::size_t n_fam = gpu_job_ids.size();
        const std::size_t n_simd = simd_cols.size();
        const std::size_t n_tg = tg_cols.size();
        const std::size_t total_cols = n_simd + n_tg;
        if (total_cols == 0) return nil;

        reserve_buffer(families_buf, n_fam * sizeof(Family));
        if (n_simd > 0) reserve_buffer(simd_tasks_buf, n_simd * sizeof(ColTask));
        if (n_tg > 0) reserve_buffer(tg_tasks_buf, n_tg * sizeof(ColTask));
        reserve_buffer(frontier_scores_buf, total_cols * sizeof(Float2));
        reserve_buffer(frontier_best_buf, total_cols * 2u * sizeof(BestCut));
        const std::size_t km1 = std::size_t(std::max(1, k - 1));
        reserve_buffer(frontier_counts_buf, total_cols * 2u * km1 * sizeof(std::uint32_t));

        auto* info = static_cast<Family*>(families_buf.contents);
        for (std::size_t fi = 0; fi < n_fam; ++fi) {
            const auto& j = jobs[std::size_t(gpu_job_ids[fi])];
            const Task& left = plan[std::size_t(j.left_id)].task;
            const Task& right = plan[std::size_t(j.right_id)].task;
            Family& fam = info[fi];
            fam.base = std::uint32_t(left.begin) * std::uint32_t(col_stride);
            fam.left = std::uint32_t(left.size);
            fam.right = std::uint32_t(right.size);
            const bool write_l = j.active_l && !j.l_nw.enabled;
            const bool write_r = j.active_r && !j.r_nw.enabled;
            fam.flags = (j.active_l ? 1u : 0u) | (j.active_r ? 2u : 0u) |
                        (write_l ? 4u : 0u) | (write_r ? 8u : 0u);
            for (int c = 0; c < k; ++c) {
                fam.total_left[c] = std::uint32_t(left.total[std::size_t(c)]);
                fam.total_right[c] = std::uint32_t(right.total[std::size_t(c)]);
            }
        }
        if (n_simd > 0)
            std::memcpy(simd_tasks_buf.contents, simd_cols.data(), n_simd * sizeof(ColTask));
        if (n_tg > 0)
            std::memcpy(tg_tasks_buf.contents, tg_cols.data(), n_tg * sizeof(ColTask));

        auto cmd = [ps->queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) throw std::runtime_error("Metal tree frontier encoder unavailable");

        id<MTLBuffer> lbl_bind = packing.enabled ? route : labels_buf;
        [enc setBuffer:banks[cur_depth & 1] offset:0 atIndex:0];
        [enc setBuffer:banks[(cur_depth + 1) & 1] offset:0 atIndex:1];
        [enc setBuffer:route offset:0 atIndex:2];
        [enc setBuffer:lbl_bind offset:0 atIndex:3];
        [enc setBuffer:families_buf offset:0 atIndex:4];
        [enc setBuffer:frontier_scores_buf offset:0 atIndex:6];
        [enc setBuffer:frontier_best_buf offset:0 atIndex:7];
        [enc setBuffer:frontier_counts_buf offset:0 atIndex:8];

        const std::uint32_t shift_cfg = packing.enabled ? std::uint32_t(packing.shift) : 32u;
        const std::uint32_t mask_cfg = packing.enabled ? packing.row_mask : 0xffffffffu;

        if (n_simd > 0) {
            FrontierConfig cfg{
                std::uint32_t(col_stride), std::uint32_t(k), std::uint32_t(min_leaf),
                shift_cfg, mask_cfg, std::uint32_t(n_simd), 0u, 0u
            };
            [enc setComputePipelineState:ps->frontier_simd(k)];
            [enc setBuffer:simd_tasks_buf offset:0 atIndex:5];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((n_simd + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (n_tg > 0) {
            FrontierConfig cfg{
                std::uint32_t(col_stride), std::uint32_t(k), std::uint32_t(min_leaf),
                shift_cfg, mask_cfg, std::uint32_t(n_tg), std::uint32_t(n_simd), 0u
            };
            [enc setComputePipelineState:ps->frontier_tg(k)];
            [enc setBuffer:tg_tasks_buf offset:0 atIndex:5];
            [enc setBytes:&cfg length:sizeof(cfg) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        return cmd;
    }

    void certify_frontier(std::deque<PlannedNode>& plan,
                          std::vector<WaveJob>& jobs,
                          const std::vector<int>& gpu_job_ids,
                          const std::vector<ColTask>& simd_cols,
                          const std::vector<ColTask>& tg_cols,
                          int cur_depth,
                          id<MTLCommandBuffer> cmd) {
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            gpu_failed = true;
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: "Metal tree frontier failed");
        }

        const auto* scores = static_cast<const Float2*>(frontier_scores_buf.contents);
        const auto* best_cuts = static_cast<const BestCut*>(frontier_best_buf.contents);
        const auto* left_counts = static_cast<const std::uint32_t*>(frontier_counts_buf.contents);
        const Entry* src_bank = (cur_depth & 1) ? second_bank : first_bank;
        const Entry* dst_bank = (cur_depth & 1) ? first_bank : second_bank;
        const Index* y_ptr = host_labels.data();
        const int* c2f = bin_cols.empty() ? nullptr : bin_cols.cont_to_feat.data();
        const std::size_t n_simd = simd_cols.size();
        const std::size_t km1 = std::size_t(std::max(1, k - 1));

        parallel_for(gpu_job_ids.size() * 2u, workers,
                     double(simd_cols.size() + tg_cols.size()) * 16.,
            [&](std::size_t item) {
                auto& j = jobs[std::size_t(gpu_job_ids[item >> 1])];
                const int side = int(item & 1u);
                const bool active = (side == 0) ? j.active_l : j.active_r;
                if (!active || j.gpu_out_len <= 0) return;
                Task& child = plan[std::size_t(side == 0 ? j.left_id : j.right_id)].task;
                NoWriteScratch& nw = (side == 0) ? j.l_nw : j.r_nw;
                const bool write_child = !nw.enabled;
                const int out_off = j.gpu_out_off;
                const int out_len = j.gpu_out_len;

                float maximum = -INFINITY;
                for (int i = 0; i < out_len; ++i) {
                    const Float2 sc = scores[std::size_t(out_off + i)];
                    maximum = std::fmax(maximum, side == 0 ? sc.x : sc.y);
                }
                const double cutoff = score_cutoff(maximum, k, child.size);
                const Entry* child_base = dst_bank + std::size_t(child.begin) * std::size_t(col_stride);
                const Entry* parent_base = src_bank + std::size_t(j.parent_begin) * std::size_t(col_stride);

                for (int i = 0; i < out_len; ++i) {
                    const std::size_t out_col = std::size_t(out_off + i);
                    const Float2 sc = scores[out_col];
                    const float s_val = (side == 0) ? sc.x : sc.y;
                    const std::uint32_t cslot = (out_col < n_simd)
                        ? simd_cols[out_col].slot
                        : tg_cols[out_col - n_simd].slot;
                    const int orig_f = c2f ? c2f[cslot] : int(cslot);
                    if (std::isnan(s_val)) {
                        child.candidates[std::size_t(orig_f)].cut = -1;
                        continue;
                    }
                    if (!std::isfinite(s_val) || double(s_val) < cutoff) continue;

                    const std::size_t side_slot = out_col * 2u + std::size_t(side);
                    const BestCut bc = best_cuts[side_slot];
                    if ((bc.flags & 1u) == 0u && bc.v_hi > bc.v_lo + feature_tolerance &&
                        int(bc.cut) >= min_leaf && child.size - int(bc.cut) >= min_leaf) {
                        // Unambiguous GPU winner: O(1) exact float64 Gini certification.
                        const int cut = int(bc.cut);
                        const int q = child.size - cut;
                        if (k == 2) {
                            const std::int64_t l0 = std::int64_t(left_counts[side_slot]);
                            const std::int64_t l1 = std::int64_t(cut) - l0;
                            const std::int64_t r0 = std::int64_t(child.total[0]) - l0;
                            const std::int64_t r1 = std::int64_t(child.total[1]) - l1;
                            const double lg = gini(l0 * l0 + l1 * l1, cut);
                            const double rg = gini(r0 * r0 + r1 * r1, q);
                            const double gs = std::fma(-double(q), rg, -double(cut) * lg);
                            child.candidates[std::size_t(orig_f)] = {gs, cut, lg, rg};
                            if (!write_child) {
                                nw.thresh[std::size_t(orig_f)] = (double(bc.v_lo) + double(bc.v_hi)) * .5;
                                nw.left0[std::size_t(orig_f)] = Index(l0);
                            }
                        } else {
                            const std::uint32_t* lc_ptr = left_counts + side_slot * km1;
                            std::int64_t ls = 0, rs = 0, rem = cut;
                            Index* nw_dst = write_child ? nullptr
                                : (nw.left_counts.data() + std::size_t(orig_f) * std::size_t(k));
                            for (int c = 0; c < k; ++c) {
                                const std::int64_t lc = (c + 1 == k) ? rem : std::int64_t(lc_ptr[c]);
                                rem -= lc;
                                const std::int64_t rc = std::int64_t(child.total[std::size_t(c)]) - lc;
                                ls += lc * lc;
                                rs += rc * rc;
                                if (nw_dst) nw_dst[c] = Index(lc);
                            }
                            const double lg = gini(ls, cut);
                            const double rg = gini(rs, q);
                            const double gs = std::fma(-double(q), rg, -double(cut) * lg);
                            child.candidates[std::size_t(orig_f)] = {gs, cut, lg, rg};
                            if (!write_child) {
                                nw.thresh[std::size_t(orig_f)] = (double(bc.v_lo) + double(bc.v_hi)) * .5;
                            }
                        }
                    } else if (write_child) {
                        const Entry* col = child_base + std::size_t(cslot) * std::size_t(child.size);
                        score_feature(child, orig_f, col, y_ptr);
                    } else {
                        const Entry* pin = parent_base + std::size_t(cslot) * std::size_t(j.parent_size);
                        stream_score_single_side(pin, j.parent_size, route_data, y_ptr,
                                                 side == 0, orig_f, child, nw);
                    }
                }
            });
    }

    void partition_frontier_host(std::deque<PlannedNode>& plan,
                                 std::vector<WaveJob>& jobs,
                                 const std::vector<int>& active_cont_pool,
                                 const std::vector<HostSlice>& raw_slices,
                                 std::size_t host_entries,
                                 int cur_depth) const {
        if (raw_slices.empty() || host_entries == 0) return;
        const Entry* src_bank = (cur_depth & 1) ? second_bank : first_bank;
        Entry* dst_bank = (cur_depth & 1) ? first_bank : second_bank;
        const Index* y_ptr = host_labels.data();
        const int* c2f = bin_cols.empty() ? nullptr : bin_cols.cont_to_feat.data();

        auto& slices = wv_slices;
        auto& batches = wv_batches;
        slices.clear();
        batches.clear();
        const std::int64_t target = std::clamp<std::int64_t>(
            std::int64_t(host_entries) / std::max(1, workers * 8), 8192, 131072);
        for (const auto& rs : raw_slices) {
            const int len = rs.feat_end - rs.feat_begin;
            if (len <= 0) continue;
            const int psz = jobs[std::size_t(rs.job_idx)].parent_size;
            const std::int64_t work = std::int64_t(psz) * len;
            const int ns = int(std::clamp<std::int64_t>(work / target, 1, len));
            for (int s = 0; s < ns; ++s) {
                const int fb = rs.feat_begin + int(std::int64_t(s) * len / ns);
                const int fe = rs.feat_begin + int(std::int64_t(s + 1) * len / ns);
                slices.push_back({rs.job_idx, fb, fe});
            }
        }
        std::int64_t acc = 0;
        int bstart = 0;
        for (int si = 0; si < int(slices.size()); ++si) {
            const auto& sl = slices[std::size_t(si)];
            const std::int64_t sw = std::int64_t(jobs[std::size_t(sl.job_idx)].parent_size) *
                                    (sl.feat_end - sl.feat_begin);
            if (acc > 0 && acc + sw > target) {
                batches.push_back({bstart, si});
                bstart = si;
                acc = 0;
            }
            acc += sw;
        }
        if (bstart < int(slices.size())) batches.push_back({bstart, int(slices.size())});

        parallel_for(batches.size(), workers, double(host_entries) * 5.,
            [&](std::size_t bi) {
                const auto& bt = batches[bi];
                for (int si = bt.begin; si < bt.end; ++si) {
                    const auto& sl = slices[std::size_t(si)];
                    auto& j = jobs[std::size_t(sl.job_idx)];
                    Task& l = plan[std::size_t(j.left_id)].task;
                    Task& r = plan[std::size_t(j.right_id)].task;
                    const Entry* p_src = src_bank + std::size_t(j.parent_begin) * std::size_t(col_stride);
                    Entry* l_dst = dst_bank + std::size_t(j.parent_begin) * std::size_t(col_stride);
                    Entry* r_dst = l_dst + std::size_t(col_stride) * std::size_t(l.size);
                    NoWriteScratch* lnw = j.l_nw.enabled ? &j.l_nw : nullptr;
                    NoWriteScratch* rnw = j.r_nw.enabled ? &j.r_nw : nullptr;
                    for (int p = sl.feat_begin; p < sl.feat_end; ++p) {
                        const int c = active_cont_pool[std::size_t(p)];
                        const int orig_f = c2f ? c2f[c] : c;
                        const Entry* in = p_src + std::size_t(c) * std::size_t(j.parent_size);
                        Entry* ol = l_dst + std::size_t(c) * std::size_t(l.size);
                        Entry* or_ = r_dst + std::size_t(c) * std::size_t(r.size);
                        partition_and_score_column(in, j.parent_size, route_data, y_ptr,
                                                   orig_f, l, ol, lnw, r, or_, rnw);
                    }
                }
            });
    }

    // Heterogeneous parallel wave BFS over untied nodes. Called both from root
    // and as exact mini-BFS tie re-entry after seeded DFS resolves a tie.
    void plan_wave(std::vector<int>& wave, std::deque<PlannedNode>& plan,
                   std::size_t& live_plan_nodes, std::size_t max_live_plan) {
        const int n_bin = bin_cols.n_bin;
        const int n_cont = bin_cols.n_cont;
        const int* c2f = (n_bin > 0) ? bin_cols.cont_to_feat.data() : nullptr;
        const std::size_t max_buf = ps ? std::size_t(ps->device.maxBufferLength) : 0u;
        const std::size_t per_col_bytes = std::max<std::size_t>(
            2u * sizeof(BestCut), 2u * std::size_t(std::max(1, k - 1)) * sizeof(std::uint32_t));
        const std::size_t max_gpu_cols = (per_col_bytes > 0) ? (max_buf / per_col_bytes) : 0u;
        const int tg_max_size =
            (k == 2) ? tg_max_size_bin : ((k <= 4) ? tg_max_size_four : tg_max_size_many);

        auto& next = wv_next;
        auto& jobs = wv_jobs;
        auto& active_cont_pool = wv_active_cont;
        auto& active_jobs = wv_active_jobs;
        auto& on_host = wv_on_host;
        auto& on_gpu = wv_on_gpu;
        auto& gpu_job_ids = wv_gpu_jobs;
        auto& simd_cols = wv_simd_cols;
        auto& tg_cols = wv_tg_cols;
        auto& host_slices = wv_host_slices;

        for (int step = 0; !wave.empty() && step < max_wave_steps; ++step) {
            const int cur_depth = plan[std::size_t(wave[0])].task.depth;
            const Entry* src_bank = (cur_depth & 1) ? second_bank : first_bank;
            next.clear();
            jobs.clear();
            active_cont_pool.clear();
            active_jobs.clear();

            for (int id : wave) {
                auto& parent = plan[std::size_t(id)];
                auto& t = parent.task;
                if (t.size < min_wave_size || t.saved_id >= 0 ||
                    plan.size() + 2 >= 2000000u || live_plan_nodes + 2 > max_live_plan)
                    continue;
                const int f = unique_best_feature(t.candidates);
                if (f < 0) continue;
                const Split sp = t.candidates[std::size_t(f)];
                if (split_gain(t, sp, n) + eps < min_gain) continue;
                const int cut = sp.cut;
                const bool win_is_bin = bin_cols.is_binary(f);
                if (win_is_bin) {
                    parent.threshold = 0.5;
                } else {
                    const int cslot = (n_bin > 0) ? bin_cols.feat_to_cont[std::size_t(f)] : f;
                    const Entry* col = src_bank + std::size_t(t.begin) * std::size_t(col_stride) +
                                       std::size_t(cslot) * std::size_t(t.size);
                    parent.threshold = (double(col[cut - 1].value) + double(col[cut].value)) * .5;
                }

                Task l{t.begin, cut, cur_depth + 1, 0, -1, true, {}};
                Task r{t.begin + cut, t.size - cut, cur_depth + 1, 0, -1, false, {}};
                if (win_is_bin) {
                    const int b = bin_cols.feat_to_bin[std::size_t(f)];
                    const Index* pones = bin_states[std::size_t(t.bin_id)].ones.data();
                    const std::size_t nb = std::size_t(n_bin);
                    l.total.resize(std::size_t(k));
                    r.total.resize(std::size_t(k));
                    for (int c = 0; c < k; ++c) {
                        const Index rv = pones[std::size_t(c) * nb + std::size_t(b)];
                        r.total[std::size_t(c)] = rv;
                        l.total[std::size_t(c)] = t.total[std::size_t(c)] - rv;
                    }
                } else {
                    l.total.assign(std::size_t(k), 0);
                    r.total = t.total;
                }

                const int first_child = int(plan.size());
                parent.children = first_child;
                l.plan_index = first_child;
                r.plan_index = first_child + 1;

                WaveJob job{};
                job.parent_id = id;
                job.left_id = first_child;
                job.right_id = first_child + 1;
                job.feat = f;
                job.cut = cut;
                job.parent_size = t.size;
                job.parent_begin = t.begin;
                job.parent_bin_id = t.bin_id;
                t.bin_id = -1;
                job.win_is_bin = win_is_bin;
                job.gpu_fam_idx = -1;
                jobs.push_back(std::move(job));

                plan.push_back({std::move(l)});
                plan.push_back({std::move(r)});
                live_plan_nodes += 2;
            }
            if (jobs.empty()) break;

            // Phase 1: Parallel wave routing across disjoint sibling row ranges.
            const Index* ids_in_bank = (n_bin > 0) ? row_ids[cur_depth & 1].data() : nullptr;
            Index* ids_out_bank = (n_bin > 0) ? row_ids[(cur_depth + 1) & 1].data() : nullptr;
            unsigned char* rptr = (n_cont > 0) ? route_data : nullptr;

            auto route_one = [&](WaveJob& j, int j_workers) {
                Task& l = plan[std::size_t(j.left_id)].task;
                Task& r = plan[std::size_t(j.right_id)].task;
                if (j.win_is_bin) {
                    l.prepare(d, max_depth, min_split, min_leaf);
                    r.prepare(d, max_depth, min_split, min_leaf);
                    j.active_l = !l.candidates.empty();
                    j.active_r = !r.candidates.empty();
                    if (j.active_l || j.active_r) {
                        const int b = bin_cols.feat_to_bin[std::size_t(j.feat)];
                        bin_cols.route_and_partition_ids(
                            ids_in_bank + j.parent_begin, j.parent_size, b, packing.row_mask,
                            rptr, ids_out_bank + j.parent_begin,
                            ids_out_bank + j.parent_begin + j.cut, true, j_workers);
                    }
                } else {
                    const int cslot = (n_bin > 0) ? bin_cols.feat_to_cont[std::size_t(j.feat)] : j.feat;
                    const Entry* col = src_bank + std::size_t(j.parent_begin) * std::size_t(col_stride) +
                                       std::size_t(cslot) * std::size_t(j.parent_size);
                    route_children_packed(col, host_labels.data(), packing, rptr, l, r,
                                          d, max_depth, min_split, min_leaf, j_workers);
                    j.active_l = !l.candidates.empty();
                    j.active_r = !r.candidates.empty();
                    if (n_bin > 0 && (j.active_l || j.active_r)) {
                        partition_ids_parallel(ids_in_bank + j.parent_begin, j.parent_size, j.cut,
                                               rptr, packing.row_mask,
                                               ids_out_bank + j.parent_begin,
                                               ids_out_bank + j.parent_begin + j.cut, j_workers);
                    }
                }
            };

            if (jobs.size() == 1) {
                route_one(jobs[0], workers);
            } else {
                std::size_t total_route_rows = 0;
                auto& small_jobs = wv_small_route;
                small_jobs.clear();
                const bool split_huge = int(jobs.size()) < workers;
                for (std::size_t ji = 0; ji < jobs.size(); ++ji) {
                    if (split_huge && jobs[ji].parent_size >= 32768) {
                        route_one(jobs[ji], workers);
                    } else {
                        small_jobs.push_back(int(ji));
                        total_route_rows += std::size_t(jobs[ji].parent_size);
                    }
                }
                if (!small_jobs.empty()) {
                    parallel_for(small_jobs.size(), workers, double(total_route_rows) * 4.,
                        [&](std::size_t idx) { route_one(jobs[std::size_t(small_jobs[idx])], 1); });
                }
            }

            // Phase 2: Propagate parent-constant markers (cut = -1), build compact
            // active continuous column lists, detect last-active-level no-write
            // children, and keep oversized parents (> tg_max_size) on CPU so a
            // single GPU threadgroup never becomes a serial straggler.
            std::size_t nowrite_children = 0;
            std::size_t gpu_entries = 0;
            std::size_t host_base_entries = 0;
            std::size_t simd_avail_entries = 0;
            std::size_t tg_avail_cols = 0;
            std::size_t bin_small_rows = 0;
            on_host.clear();
            on_gpu.clear();
            auto& simd_jobs = wv_simd_jobs;
            auto& tg_jobs = wv_tg_jobs;
            simd_jobs.clear();
            tg_jobs.clear();
            for (int ji = 0; ji < int(jobs.size()); ++ji) {
                auto& j = jobs[std::size_t(ji)];
                if (!j.active_l && !j.active_r) {
                    release_bin(j.parent_bin_id);
                    continue;
                }
                const auto& pcand = plan[std::size_t(j.parent_id)].task.candidates;
                Task& l = plan[std::size_t(j.left_id)].task;
                Task& r = plan[std::size_t(j.right_id)].task;
                j.cont_off = int(active_cont_pool.size());
                for (int c = 0; c < n_cont; ++c) {
                    const int orig_f = c2f ? c2f[c] : c;
                    if (pcand[std::size_t(orig_f)].cut < 0) {
                        if (j.active_l) l.candidates[std::size_t(orig_f)].cut = -1;
                        if (j.active_r) r.candidates[std::size_t(orig_f)].cut = -1;
                    } else {
                        active_cont_pool.push_back(c);
                    }
                }
                j.cont_len = int(active_cont_pool.size()) - j.cont_off;
                if (j.cont_len > 0) {
                    const std::size_t je = std::size_t(j.parent_size) * std::size_t(j.cont_len);
                    if (j.parent_size <= simd_max_size) {
                        simd_jobs.push_back(ji);
                        on_gpu.push_back(ji);
                        gpu_entries += je;
                        simd_avail_entries += je;
                    } else if (j.parent_size <= tg_max_size) {
                        tg_jobs.push_back(ji);
                        tg_avail_cols += std::size_t(j.cont_len);
                    } else {
                        on_host.push_back(ji);
                        host_base_entries += je;
                    }
                }
                if (n_bin > 0) bin_small_rows += std::size_t(std::min(l.size, r.size));
                if (j.active_l && l.size >= 32 && is_last_active_level(l, max_depth, min_split, min_leaf))
                    ++nowrite_children;
                if (j.active_r && r.size >= 32 && is_last_active_level(r, max_depth, min_split, min_leaf))
                    ++nowrite_children;
                active_jobs.push_back(ji);
            }
            // Only offload Tier-B threadgroup columns when enough threadgroups exist
            // to saturate the GPU; sparse large columns finish faster on CPU cores.
            if (tg_avail_cols >= tg_min_cols) {
                for (int ji : tg_jobs) {
                    const auto& j = jobs[std::size_t(ji)];
                    on_gpu.push_back(ji);
                    gpu_entries += std::size_t(j.parent_size) * std::size_t(j.cont_len);
                }
            } else {
                for (int ji : tg_jobs) {
                    const auto& j = jobs[std::size_t(ji)];
                    on_host.push_back(ji);
                    host_base_entries += std::size_t(j.parent_size) * std::size_t(j.cont_len);
                }
                tg_jobs.clear();
            }

            const bool use_nowrite = (n_cont > 0 && nowrite_children > 0 && allow_nowrite(nowrite_children));
            if (use_nowrite) {
                for (int ji : active_jobs) {
                    auto& j = jobs[std::size_t(ji)];
                    Task& l = plan[std::size_t(j.left_id)].task;
                    Task& r = plan[std::size_t(j.right_id)].task;
                    if (j.active_l && l.size >= 32 && is_last_active_level(l, max_depth, min_split, min_leaf))
                        init_nowrite(j.l_nw);
                    if (j.active_r && r.size >= 32 && is_last_active_level(r, max_depth, min_split, min_leaf))
                        init_nowrite(j.r_nw);
                }
            }

            // Exact single-line descendant offload selector matched by
            // benchmarks/decision_tree_continuous_ablation.py.
            if (on_gpu.size()*d < 512 || gpu_entries < 1000000) {
                on_host.insert(on_host.end(), on_gpu.begin(), on_gpu.end());
                on_gpu.clear();
            }

            gpu_job_ids.clear();
            simd_cols.clear();
            tg_cols.clear();
            host_slices.clear();
            std::size_t host_entries = 0;
            std::size_t gpu_simd_entries = 0;
            std::size_t gpu_tg_entries = 0;

            for (int ji : on_host) {
                const auto& j = jobs[std::size_t(ji)];
                if (j.cont_len > 0) {
                    host_slices.push_back({ji, j.cont_off, j.cont_off + j.cont_len});
                    host_entries += std::size_t(j.parent_size) * std::size_t(j.cont_len);
                }
            }

            const std::size_t bin_credit = (n_bin > 0) ? (bin_small_rows * 2u) : 0u;
            if (!on_gpu.empty()) {
                const std::size_t total_work = host_base_entries + gpu_entries + bin_credit;
                const double simd_ratio =
                    double(simd_avail_entries) / double(std::max<std::size_t>(1u, gpu_entries));
                std::size_t target_gpu = 0;
                const double init_frac = (n_bin > 0) ? init_gpu_frac_mixed
                                                     : ((k == 2) ? init_gpu_frac_bin : init_gpu_frac_mc);
                if (ema_cpu_rate > 0.0) {
                    const double est_gpu =
                        (ema_simd_rate > 0.0 && ema_tg_rate > 0.0)
                            ? (ema_tg_rate + simd_ratio * (ema_simd_rate - ema_tg_rate))
                            : (simd_ratio >= 0.5 && ema_simd_rate > 0.0
                                   ? ema_simd_rate
                                   : (ema_tg_rate > 0.0 ? ema_tg_rate : ema_simd_rate));
                    if (est_gpu > 0.0) {
                        const double net = double(total_work) - ema_cpu_rate * gpu_launch_overhead_ms;
                        if (net > 0.0) {
                            const double raw = net * est_gpu / (est_gpu + ema_cpu_rate);
                            const double lo = double(total_work) * 0.15;
                            const double hi = double(total_work) * 0.90;
                            target_gpu = std::min(gpu_entries, std::size_t(std::clamp(raw, lo, hi)));
                        }
                    } else {
                        target_gpu = std::min(gpu_entries, std::size_t(double(total_work) * init_frac));
                    }
                } else {
                    target_gpu = std::min(gpu_entries, std::size_t(double(total_work) * init_frac));
                }
                std::size_t assigned_gpu = 0;

                // Assign smallest TG parents to GPU first so largest ones spill to CPU.
                if (tg_jobs.size() > 1) {
                    std::sort(tg_jobs.begin(), tg_jobs.end(), [&](int a, int b) {
                        return jobs[std::size_t(a)].parent_size < jobs[std::size_t(b)].parent_size;
                    });
                }

                auto assign_group = [&](const std::vector<int>& group, std::vector<ColTask>& dst_cols,
                                        std::size_t& tier_entries) {
                    for (int ji : group) {
                        auto& j = jobs[std::size_t(ji)];
                        const std::size_t rem_cols =
                            (simd_cols.size() + tg_cols.size() < max_gpu_cols)
                                ? (max_gpu_cols - simd_cols.size() - tg_cols.size())
                                : 0u;
                        int take = 0;
                        if (assigned_gpu < target_gpu && rem_cols > 0) {
                            const std::size_t want_entries = target_gpu - assigned_gpu;
                            const std::size_t job_entries =
                                std::size_t(j.parent_size) * std::size_t(j.cont_len);
                            if (job_entries <= want_entries) {
                                take = j.cont_len;
                            } else {
                                take = int((want_entries + std::size_t(j.parent_size) - 1u) /
                                           std::size_t(j.parent_size));
                                take = std::clamp(take, 1, j.cont_len);
                            }
                            take = int(std::min<std::size_t>(std::size_t(take), rem_cols));
                        }
                        if (take > 0) {
                            const std::uint32_t fi = std::uint32_t(gpu_job_ids.size());
                            j.gpu_fam_idx = int(fi);
                            j.gpu_out_off = int(dst_cols.size());
                            j.gpu_out_len = take;
                            gpu_job_ids.push_back(ji);
                            for (int ci = 0; ci < take; ++ci) {
                                dst_cols.push_back({fi, std::uint32_t(active_cont_pool[std::size_t(j.cont_off + ci)])});
                            }
                            const std::size_t taken_e = std::size_t(j.parent_size) * std::size_t(take);
                            assigned_gpu += taken_e;
                            tier_entries += taken_e;
                        }
                        if (take < j.cont_len) {
                            host_slices.push_back({ji, j.cont_off + take, j.cont_off + j.cont_len});
                            host_entries += std::size_t(j.parent_size) * std::size_t(j.cont_len - take);
                        }
                    }
                };
                assign_group(simd_jobs, simd_cols, gpu_simd_entries);
                const int simd_total = int(simd_cols.size());
                assign_group(tg_jobs, tg_cols, gpu_tg_entries);
                for (int ji : tg_jobs) {
                    if (jobs[std::size_t(ji)].gpu_fam_idx >= 0)
                        jobs[std::size_t(ji)].gpu_out_off += simd_total;
                }
            }

            // Phase 3: Overlap async GPU frontier with CPU continuous columns
            // AND CPU bitpacked binary column counting, updating online throughput EMAs.
            auto update_ema = [](double& ema, double sample) {
                ema = (ema <= 0.0) ? sample : (0.35 * ema + 0.65 * sample);
            };
            if (!simd_cols.empty() || !tg_cols.empty()) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cmd =
                        submit_frontier(plan, jobs, gpu_job_ids, simd_cols, tg_cols, cur_depth);
                    struct CmdGuard {
                        id<MTLCommandBuffer> buf;
                        bool* failed;
                        ~CmdGuard() {
                            if (buf) {
                                [buf waitUntilCompleted];
                                if (buf.status != MTLCommandBufferStatusCompleted) *failed = true;
                            }
                        }
                    } cmd_guard{cmd, &gpu_failed};
                    const auto tc0 = std::chrono::steady_clock::now();
                    partition_frontier_host(plan, jobs, active_cont_pool, host_slices, host_entries, cur_depth);
                    update_binary_wave(plan, jobs, active_jobs, cur_depth + 1);
                    const auto tc1 = std::chrono::steady_clock::now();
                    if (cmd) {
                        [cmd waitUntilCompleted];
                        cmd_guard.buf = nil;
                        if (cmd.status != MTLCommandBufferStatusCompleted) {
                            gpu_failed = true;
                            throw std::runtime_error(
                                cmd.error.localizedDescription.UTF8String ?: "Metal tree frontier failed");
                        }
                        const auto tw1 = std::chrono::steady_clock::now();
                        const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                        const double wait_ms = std::chrono::duration<double, std::milli>(tw1 - tc1).count();
                        const std::size_t cpu_work = host_entries + bin_credit;
                        if (cpu_work >= 250000u && cpu_ms > 0.05) {
                            update_ema(ema_cpu_rate, double(cpu_work) / cpu_ms);
                        }
                        const std::size_t gpu_done = gpu_simd_entries + gpu_tg_entries;
                        const double ghw_ms = (cmd.GPUEndTime > cmd.GPUStartTime)
                            ? (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0
                            : (cpu_ms + wait_ms);
                        const double slope_ms = (wait_ms > 0.05)
                            ? std::max(ghw_ms, (cpu_ms + wait_ms) - gpu_launch_overhead_ms)
                            : ghw_ms;
                        if (gpu_done >= 250000u && slope_ms > 0.05) {
                            double g_rate = double(gpu_done) / slope_ms;
                            // When GPU finishes well before CPU, push the next wave's
                            // share upward so Apple GPU occupancy/DVFS can scale up.
                            if (wait_ms < 0.03 && cpu_ms > ghw_ms + gpu_launch_overhead_ms + 0.15) {
                                g_rate *= 1.35;
                            }
                            if (gpu_simd_entries * 5u >= gpu_done * 3u) update_ema(ema_simd_rate, g_rate);
                            else if (gpu_tg_entries * 5u >= gpu_done * 3u) update_ema(ema_tg_rate, g_rate);
                            else {
                                update_ema(ema_simd_rate, g_rate);
                                update_ema(ema_tg_rate, g_rate);
                            }
                        }
                        certify_frontier(plan, jobs, gpu_job_ids, simd_cols, tg_cols, cur_depth, cmd);
                    }
                }
            } else {
                const std::size_t cpu_work = host_entries + bin_credit;
                const bool measure = (cpu_work >= 1000000u);
                const auto tc0 = measure ? std::chrono::steady_clock::now()
                                         : std::chrono::steady_clock::time_point{};
                partition_frontier_host(plan, jobs, active_cont_pool, host_slices, host_entries, cur_depth);
                update_binary_wave(plan, jobs, active_jobs, cur_depth + 1);
                if (measure) {
                    const double cpu_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                    if (cpu_ms > 0.05) update_ema(ema_cpu_rate, double(cpu_work) / cpu_ms);
                }
            }

            // Phase 4: Finalize last-active-level no-write splits and queue next wave.
            for (int ji : active_jobs) {
                auto& j = jobs[std::size_t(ji)];
                Task& l = plan[std::size_t(j.left_id)].task;
                Task& r = plan[std::size_t(j.right_id)].task;
                if (j.l_nw.enabled) {
                    const Index* bones = (l.bin_id >= 0) ? bin_states[std::size_t(l.bin_id)].ones.data() : nullptr;
                    finalize_nowrite(l, j.l_nw, bones);
                } else if (j.active_l) {
                    next.push_back(j.left_id);
                }
                if (j.r_nw.enabled) {
                    const Index* bones = (r.bin_id >= 0) ? bin_states[std::size_t(r.bin_id)].ones.data() : nullptr;
                    finalize_nowrite(r, j.r_nw, bones);
                } else if (j.active_r) {
                    next.push_back(j.right_id);
                }
            }
            wave.swap(next);
        }
    }

    void split_node_dfs(Task& t, int node, int f, int known, Task& l, Task& r) {
        const int n_bin = bin_cols.n_bin;
        const int n_cont = bin_cols.n_cont;
        const Entry* source = ((t.depth & 1) ? second_bank : first_bank) +
                              std::size_t(t.begin) * std::size_t(col_stride);
        Entry* target = ((t.depth & 1) ? first_bank : second_bank) +
                        std::size_t(t.begin) * std::size_t(col_stride);
        const bool win_is_bin = bin_cols.is_binary(f);
        unsigned char* rptr = (n_cont > 0) ? route_data : nullptr;
        nodes[std::size_t(node)].feature = f;

        if (win_is_bin) {
            nodes[std::size_t(node)].threshold = 0.5;
            const int b = bin_cols.feat_to_bin[std::size_t(f)];
            const Index* pones = bin_states[std::size_t(t.bin_id)].ones.data();
            const std::size_t nb = std::size_t(n_bin);
            for (int c = 0; c < k; ++c) {
                const Index rv = pones[std::size_t(c) * nb + std::size_t(b)];
                const Index pv = r.total[std::size_t(c)];
                r.total[std::size_t(c)] = rv;
                l.total[std::size_t(c)] = pv - rv;
            }
            l.prepare(d, max_depth, min_split, min_leaf);
            r.prepare(d, max_depth, min_split, min_leaf);
            if (!l.candidates.empty() || !r.candidates.empty()) {
                bin_cols.route_and_partition_ids(
                    row_ids[t.depth & 1].data() + t.begin, t.size, b, packing.row_mask, rptr,
                    row_ids[(t.depth + 1) & 1].data() + t.begin,
                    row_ids[(t.depth + 1) & 1].data() + t.begin + l.size, true, workers);
            }
        } else {
            const int cslot = (n_bin > 0) ? bin_cols.feat_to_cont[std::size_t(f)] : f;
            const Entry* chosen = source + std::size_t(cslot) * std::size_t(t.size);
            nodes[std::size_t(node)].threshold =
                (double(chosen[l.size - 1].value) + double(chosen[l.size].value)) * .5;
            route_children_packed(chosen, host_labels.data(), packing, rptr, l, r,
                                  d, max_depth, min_split, min_leaf, workers);
            if (n_bin > 0 && (!l.candidates.empty() || !r.candidates.empty())) {
                partition_ids_parallel(
                    row_ids[t.depth & 1].data() + t.begin, t.size, l.size, rptr, packing.row_mask,
                    row_ids[(t.depth + 1) & 1].data() + t.begin,
                    row_ids[(t.depth + 1) & 1].data() + t.begin + l.size, workers);
            }
        }

        if (l.candidates.empty() && r.candidates.empty()) {
            release_bin(t.bin_id);
            return;
        }

        // Propagate already-known ancestor constants so mini-BFS re-entry never
        // reads unpartitioned columns.
        for (int i = 0; i < known; ++i) {
            const int cf = order[std::size_t(i)];
            if (!l.candidates.empty()) l.candidates[std::size_t(cf)].cut = -1;
            if (!r.candidates.empty()) r.candidates[std::size_t(cf)].cut = -1;
        }

        NoWriteScratch l_nw, r_nw;
        if (n_cont > 0 && allow_nowrite(2)) {
            if (l.size >= 64 && is_last_active_level(l, max_depth, min_split, min_leaf)) init_nowrite(l_nw);
            if (r.size >= 64 && is_last_active_level(r, max_depth, min_split, min_leaf)) init_nowrite(r_nw);
        }

        const int active = d - known;
        const Index* y_ptr = host_labels.data();
        if (n_bin == 0) {
            constexpr int entries_per_chunk = 8192;
            const auto work = std::int64_t(t.size) * active;
            const int chunks = int(std::clamp<std::int64_t>(work / entries_per_chunk, 1, active));
            NoWriteScratch* lnw = l_nw.enabled ? &l_nw : nullptr;
            NoWriteScratch* rnw = r_nw.enabled ? &r_nw : nullptr;
            parallel_for(std::size_t(chunks), workers, double(work) * 5., [&](std::size_t chunk) {
                const int begin = int(chunk * std::size_t(active) / std::size_t(chunks));
                const int end = int((chunk + 1) * std::size_t(active) / std::size_t(chunks));
                for (int j = begin; j < end; ++j) {
                    const int feature = order[std::size_t(known + j)];
                    const Entry* in = source + std::size_t(feature) * std::size_t(t.size);
                    Entry* ol = target + std::size_t(feature) * std::size_t(l.size);
                    Entry* or_ = target + std::size_t(col_stride) * std::size_t(l.size) +
                                 std::size_t(feature) * std::size_t(r.size);
                    partition_and_score_column(in, t.size, rptr, y_ptr, feature,
                                               l, ol, lnw, r, or_, rnw);
                }
            });
        } else {
            if (n_cont > 0) {
                std::vector<int> active_cont;
                active_cont.reserve(std::size_t(n_cont));
                for (int j = 0; j < active; ++j) {
                    const int feat = order[std::size_t(known + j)];
                    if (!bin_cols.is_binary(feat)) active_cont.push_back(feat);
                }
                const int ac = int(active_cont.size());
                if (ac > 0) {
                    constexpr int entries_per_chunk = 8192;
                    const auto work = std::int64_t(t.size) * ac;
                    const int chunks = int(std::clamp<std::int64_t>(work / entries_per_chunk, 1, ac));
                    NoWriteScratch* lnw = l_nw.enabled ? &l_nw : nullptr;
                    NoWriteScratch* rnw = r_nw.enabled ? &r_nw : nullptr;
                    parallel_for(std::size_t(chunks), workers, double(work) * 5., [&](std::size_t chunk) {
                        const int begin = int(chunk * std::size_t(ac) / std::size_t(chunks));
                        const int end = int((chunk + 1) * std::size_t(ac) / std::size_t(chunks));
                        for (int j = begin; j < end; ++j) {
                            const int feat = active_cont[std::size_t(j)];
                            const int c = bin_cols.feat_to_cont[std::size_t(feat)];
                            const Entry* in = source + std::size_t(c) * std::size_t(t.size);
                            Entry* ol = target + std::size_t(c) * std::size_t(l.size);
                            Entry* or_ = target + std::size_t(col_stride) * std::size_t(l.size) +
                                         std::size_t(c) * std::size_t(r.size);
                            partition_and_score_column(in, t.size, rptr, y_ptr, feat,
                                                       l, ol, lnw, r, or_, rnw);
                        }
                    });
                }
            }
            update_binary_children(t.bin_id, t.depth + 1, l, r, workers);
        }

        if (l_nw.enabled) {
            const Index* bones = (l.bin_id >= 0) ? bin_states[std::size_t(l.bin_id)].ones.data() : nullptr;
            finalize_nowrite(l, l_nw, bones);
        }
        if (r_nw.enabled) {
            const Index* bones = (r.bin_id >= 0) ? bin_states[std::size_t(r.bin_id)].ones.data() : nullptr;
            finalize_nowrite(r, r_nw, bones);
        }
    }

    // Zero-allocation L1D-resident subtree finish for small tied DFS subtrees.
    // Skips 4-byte global row_map renumbering for tiny roots (<= tiny_direct_limit).
    void finish_small_subtree(Task& root_sub, int root_node, int root_feat, int root_known,
                              const Split& root_split) {
        const int sz = root_sub.size;
        const int left = root_split.cut;
        const int right = sz - left;
        const Entry* src0 = ((root_sub.depth & 1) ? second_bank : first_bank) +
                            std::size_t(root_sub.begin) * std::size_t(d);
        Entry* dst0 = ((root_sub.depth & 1) ? first_bank : second_bank) +
                      std::size_t(root_sub.begin) * std::size_t(d);
        const Entry* chosen0 = src0 + std::size_t(root_feat) * std::size_t(sz);
        nodes[std::size_t(root_node)].feature = root_feat;
        nodes[std::size_t(root_node)].threshold =
            (double(chosen0[left - 1].value) + double(chosen0[left].value)) * .5;

        SmallTask l0{root_sub.begin, left, root_sub.depth + 1, root_known, root_node, true, -1, 0, {}};
        SmallTask r0{root_sub.begin + left, right, root_sub.depth + 1, root_known, root_node, false, -1, 0, {}};
        const std::uint32_t row_mask = packing.row_mask;
        const std::uint32_t label_mask = ~row_mask;
        const unsigned shift = packing.shift;
        const bool packed = packing.enabled;
        const bool count_left = (left <= right);
        const bool renumber = (sz > tiny_direct_limit) && (n > 4096);

        unsigned char local_goes_left[small_subtree_limit];
        if (!packed && renumber && int(sub_local_labels.size()) < sz) {
            sub_local_labels.resize(std::size_t(sz));
        }
        unsigned char* rptr = renumber ? local_goes_left : route_data;
        Index* local_labels_buf = (!packed && renumber) ? sub_local_labels.data() : nullptr;
        const Index* sub_y = packed ? nullptr : (renumber ? local_labels_buf : host_labels.data());

        if (renumber) {
            if (row_map.size() < std::size_t(n)) row_map.resize(std::size_t(n));
            Index* __restrict rmap = row_map.data();
            if (count_left) {
                for (int i = 0; i < left; ++i) {
                    const std::uint32_t pid = std::uint32_t(chosen0[i].row);
                    const std::uint32_t gr = pid & row_mask;
                    rmap[gr] = i;
                    const int lbl = packed ? int(pid >> shift) : host_labels[gr];
                    if (!packed) local_labels_buf[i] = lbl;
                    ++l0.total[lbl];
                }
                for (int i = left; i < sz; ++i) {
                    const std::uint32_t gr = std::uint32_t(chosen0[i].row) & row_mask;
                    rmap[gr] = i;
                    if (!packed) local_labels_buf[i] = host_labels[gr];
                }
                for (int c = 0; c < k; ++c) r0.total[c] = root_sub.total[std::size_t(c)] - l0.total[c];
            } else {
                for (int i = 0; i < left; ++i) {
                    const std::uint32_t gr = std::uint32_t(chosen0[i].row) & row_mask;
                    rmap[gr] = i;
                    if (!packed) local_labels_buf[i] = host_labels[gr];
                }
                for (int i = left; i < sz; ++i) {
                    const std::uint32_t pid = std::uint32_t(chosen0[i].row);
                    const std::uint32_t gr = pid & row_mask;
                    rmap[gr] = i;
                    const int lbl = packed ? int(pid >> shift) : host_labels[gr];
                    if (!packed) local_labels_buf[i] = lbl;
                    ++r0.total[lbl];
                }
                for (int c = 0; c < k; ++c) l0.total[c] = root_sub.total[std::size_t(c)] - r0.total[c];
            }
            const bool la = prepare_small_task(l0);
            const bool ra = prepare_small_task(r0);
            if (la || ra) {
                Split* lc = la ? (sub_cand_slab.data() + std::size_t(l0.cand_slot) * std::size_t(d)) : nullptr;
                Split* rc = ra ? (sub_cand_slab.data() + std::size_t(r0.cand_slot) * std::size_t(d)) : nullptr;
                const int active = d - root_known;
                const auto work = std::int64_t(sz) * active;
                const double ns_per_entry = (k == 2) ? 2.5 : 5.0;
                const int chunks = int(std::clamp<std::int64_t>(work / 4096, 1, active));
                parallel_for(std::size_t(chunks), workers, double(work) * ns_per_entry, [&](std::size_t chunk) {
                    constexpr int cap = 256;
                    Entry buf_l[cap], buf_r[cap];
                    const int jb = int(std::int64_t(chunk) * active / chunks);
                    const int je = int(std::int64_t(chunk + 1) * active / chunks);
                    for (int j = jb; j < je; ++j) {
                        const int feat = order[std::size_t(root_known + j)];
                        const Entry* in = src0 + std::size_t(feat) * std::size_t(sz);
                        Entry* ol = dst0 + std::size_t(feat) * std::size_t(left);
                        Entry* or_ = dst0 + std::size_t(d) * std::size_t(left) +
                                     std::size_t(feat) * std::size_t(right);
                        int lp = 0, rp = 0;
                        for (int i = 0; i < sz; i += cap) {
                            const int cnt = std::min(cap, sz - i);
                            int bl = 0, br = 0;
                            for (int m = 0; m < cnt; ++m) {
                                Entry e = in[i + m];
                                const std::uint32_t raw = std::uint32_t(e.row);
                                const Index lr = rmap[raw & row_mask];
                                const unsigned g = unsigned(lr < left);
                                e.row = static_cast<Index>((raw & label_mask) | std::uint32_t(lr));
                                buf_l[bl] = e;
                                buf_r[br] = e;
                                bl += int(g);
                                br += int(1u - g);
                            }
                            if (la && bl) {
                                std::memcpy(ol + lp, buf_l, std::size_t(bl) * sizeof(Entry));
                                lp += bl;
                            }
                            if (ra && br) {
                                std::memcpy(or_ + rp, buf_r, std::size_t(br) * sizeof(Entry));
                                rp += br;
                            }
                        }
                        if (la) score_split_raw(lc[feat], left, l0.total, l0.squares, ol, sub_y);
                        if (ra) score_split_raw(rc[feat], right, r0.total, r0.squares, or_, sub_y);
                    }
                });
            }
        } else {
            if (count_left) {
                for (int i = 0; i < left; ++i) {
                    const std::uint32_t pid = std::uint32_t(chosen0[i].row);
                    const std::uint32_t gr = pid & row_mask;
                    rptr[gr] = 1;
                    ++l0.total[packed ? int(pid >> shift) : host_labels[gr]];
                }
                for (int i = left; i < sz; ++i) rptr[std::uint32_t(chosen0[i].row) & row_mask] = 0;
                for (int c = 0; c < k; ++c) r0.total[c] = root_sub.total[std::size_t(c)] - l0.total[c];
            } else {
                for (int i = 0; i < left; ++i) rptr[std::uint32_t(chosen0[i].row) & row_mask] = 1;
                for (int i = left; i < sz; ++i) {
                    const std::uint32_t pid = std::uint32_t(chosen0[i].row);
                    const std::uint32_t gr = pid & row_mask;
                    rptr[gr] = 0;
                    ++r0.total[packed ? int(pid >> shift) : host_labels[gr]];
                }
                for (int c = 0; c < k; ++c) l0.total[c] = root_sub.total[std::size_t(c)] - r0.total[c];
            }
            const bool la = prepare_small_task(l0);
            const bool ra = prepare_small_task(r0);
            if (la || ra) {
                Split* lc = la ? (sub_cand_slab.data() + std::size_t(l0.cand_slot) * std::size_t(d)) : nullptr;
                Split* rc = ra ? (sub_cand_slab.data() + std::size_t(r0.cand_slot) * std::size_t(d)) : nullptr;
                const int active = d - root_known;
                for (int j = 0; j < active; ++j) {
                    const int feat = order[std::size_t(root_known + j)];
                    const Entry* in = src0 + std::size_t(feat) * std::size_t(sz);
                    Entry* ol = dst0 + std::size_t(feat) * std::size_t(left);
                    Entry* or_ = dst0 + std::size_t(d) * std::size_t(left) +
                                 std::size_t(feat) * std::size_t(right);
                    partition_small_entries(in, sz, rptr, row_mask, la, ol, ra, or_);
                    if (la) score_split_raw(lc[feat], left, l0.total, l0.squares, ol, sub_y);
                    if (ra) score_split_raw(rc[feat], right, r0.total, r0.squares, or_, sub_y);
                }
            }
        }

        sub_stack.clear();
        sub_stack.push_back(r0);
        sub_stack.push_back(l0);

        while (!sub_stack.empty()) {
            SmallTask t = sub_stack.back();
            sub_stack.pop_back();
            const int node = append_small_node(t);
            if (t.cand_slot < 0) continue;
            int known = t.known_constants;
            const Split* tc = sub_cand_slab.data() + std::size_t(t.cand_slot) * std::size_t(d);
            const int f = select_feature_raw(tc, known, order, constants, seed);
            if (f < 0) {
                release_sub_cand(t.cand_slot);
                continue;
            }
            const Split sp = tc[f];
            release_sub_cand(t.cand_slot);
            const int lsz = sp.cut, rsz = t.size - lsz;
            const double gain = (double(t.size) / n) *
                std::fma(-double(lsz) / t.size, sp.left_gini,
                         std::fma(-double(rsz) / t.size, sp.right_gini, gini(t.squares, t.size)));
            if (gain + eps < min_gain) continue;

            const Entry* source = ((t.depth & 1) ? second_bank : first_bank) +
                                  std::size_t(t.begin) * std::size_t(d);
            Entry* target = ((t.depth & 1) ? first_bank : second_bank) +
                            std::size_t(t.begin) * std::size_t(d);
            const Entry* chosen = source + std::size_t(f) * std::size_t(t.size);
            nodes[std::size_t(node)].feature = f;
            nodes[std::size_t(node)].threshold =
                (double(chosen[lsz - 1].value) + double(chosen[lsz].value)) * .5;

            SmallTask l{t.begin, lsz, t.depth + 1, known, node, true, -1, 0, {}};
            SmallTask r{t.begin + lsz, rsz, t.depth + 1, known, node, false, -1, 0, {}};
            if (lsz <= rsz) {
                for (int i = 0; i < lsz; ++i) {
                    const std::uint32_t pid = std::uint32_t(chosen[i].row);
                    const std::uint32_t row = pid & row_mask;
                    rptr[row] = 1;
                    ++l.total[packed ? int(pid >> shift) : sub_y[row]];
                }
                for (int i = lsz; i < t.size; ++i) rptr[std::uint32_t(chosen[i].row) & row_mask] = 0;
                for (int c = 0; c < k; ++c) r.total[c] = t.total[c] - l.total[c];
            } else {
                for (int i = 0; i < lsz; ++i) rptr[std::uint32_t(chosen[i].row) & row_mask] = 1;
                for (int i = lsz; i < t.size; ++i) {
                    const std::uint32_t pid = std::uint32_t(chosen[i].row);
                    const std::uint32_t row = pid & row_mask;
                    rptr[row] = 0;
                    ++r.total[packed ? int(pid >> shift) : sub_y[row]];
                }
                for (int c = 0; c < k; ++c) l.total[c] = t.total[c] - r.total[c];
            }

            const bool la = prepare_small_task(l);
            const bool ra = prepare_small_task(r);
            if (la || ra) {
                Split* lc = la ? (sub_cand_slab.data() + std::size_t(l.cand_slot) * std::size_t(d)) : nullptr;
                Split* rc = ra ? (sub_cand_slab.data() + std::size_t(r.cand_slot) * std::size_t(d)) : nullptr;
                const int active = d - known;
                const auto work = std::int64_t(t.size) * active;
                const double ns_per_entry = (k == 2) ? 2.5 : 5.0;
                if (work >= 16384 && double(work) * ns_per_entry >= 50e3 && active > 1) {
                    const int chunks = int(std::clamp<std::int64_t>(work / 4096, 1, active));
                    parallel_for(std::size_t(chunks), workers, double(work) * ns_per_entry, [&](std::size_t chunk) {
                        const int jb = int(std::int64_t(chunk) * active / chunks);
                        const int je = int(std::int64_t(chunk + 1) * active / chunks);
                        for (int j = jb; j < je; ++j) {
                            const int feat = order[std::size_t(known + j)];
                            const Entry* in = source + std::size_t(feat) * std::size_t(t.size);
                            Entry* ol = target + std::size_t(feat) * std::size_t(lsz);
                            Entry* or_ = target + std::size_t(d) * std::size_t(lsz) +
                                         std::size_t(feat) * std::size_t(rsz);
                            partition_small_entries(in, t.size, rptr, row_mask, la, ol, ra, or_);
                            if (la) score_split_raw(lc[feat], lsz, l.total, l.squares, ol, sub_y);
                            if (ra) score_split_raw(rc[feat], rsz, r.total, r.squares, or_, sub_y);
                        }
                    });
                } else {
                    for (int j = 0; j < active; ++j) {
                        const int feat = order[std::size_t(known + j)];
                        const Entry* in = source + std::size_t(feat) * std::size_t(t.size);
                        Entry* ol = target + std::size_t(feat) * std::size_t(lsz);
                        Entry* or_ = target + std::size_t(d) * std::size_t(lsz) +
                                     std::size_t(feat) * std::size_t(rsz);
                        partition_small_entries(in, t.size, rptr, row_mask, la, ol, ra, or_);
                        if (la) score_split_raw(lc[feat], lsz, l.total, l.squares, ol, sub_y);
                        if (ra) score_split_raw(rc[feat], rsz, r.total, r.squares, or_, sub_y);
                    }
                }
            }
            sub_stack.push_back(r);
            sub_stack.push_back(l);
        }
    }

public:
    std::vector<Node> nodes;
    std::vector<Index> counts;
    int depth = 0;

    MetalTraining(const float* input, const Index* y, int rows, int dim, int classes,
                  int maxdepth, int minsplit, int minleaf, unsigned rng_seed, double mingain)
        : x(input), host_labels(y, y + rows), n(rows), d(dim), k(classes),
          max_depth(maxdepth), min_split(minsplit), min_leaf(minleaf),
          seed(rng_seed), min_gain(mingain),
          workers(std::max(1, int(std::thread::hardware_concurrency()))),
          packing(make_label_packing(rows, classes)),
          order(std::size_t(dim)), constants(std::size_t(dim)) {
        const auto entries = std::size_t(n) * std::size_t(d);
        if (entries > UINT32_MAX) throw InputError("Metal tree matrix exceeds 32-bit indexing");
        std::iota(order.begin(), order.end(), 0);
    }

    ~MetalTraining() {
        if (ws && ps && !gpu_failed && getpid() == metal_owner_process.load(std::memory_order_relaxed)) {
            ws->device = ps->device;
            ws->banks[0] = banks[0];
            ws->banks[1] = banks[1];
            ws->route = route;
            ws->labels_buf = labels_buf;
            ws->families_buf = families_buf;
            ws->simd_tasks_buf = simd_tasks_buf;
            ws->tg_tasks_buf = tg_tasks_buf;
            ws->frontier_scores_buf = frontier_scores_buf;
            ws->frontier_best_buf = frontier_best_buf;
            ws->frontier_counts_buf = frontier_counts_buf;
            ws->row_ids[0].swap(row_ids[0]);
            ws->row_ids[1].swap(row_ids[1]);
            ws->row_map.swap(row_map);
            banks[0] = nil;
            banks[1] = nil;
            route = nil;
            labels_buf = nil;
            families_buf = nil;
            simd_tasks_buf = nil;
            tg_tasks_buf = nil;
            frontier_scores_buf = nil;
            frontier_best_buf = nil;
            frontier_counts_buf = nil;
            workspace_pool().release(std::move(ws));
        }
    }

    bool used_device() const noexcept { return ps != nullptr; }

    void run() {
        const std::size_t entries = std::size_t(n) * std::size_t(d);
        Task root{0, n, 0, 0, -1, false, std::vector<Index>(std::size_t(k))};
        for (Index lbl : host_labels) {
            if (lbl < 0 || lbl >= k) throw InputError("invalid class index");
            ++root.total[std::size_t(lbl)];
        }
        root.prepare(d, max_depth, min_split, min_leaf);
        if (root.candidates.empty()) {
            constexpr std::size_t block = 65536;
            parallel_for((entries + block - 1) / block, workers, double(entries) * 1.5,
                [&](std::size_t bi) {
                    const std::size_t begin = bi * block;
                    const std::size_t end = std::min(begin + block, entries);
                    for (std::size_t i = begin; i < end; ++i)
                        if (!std::isfinite(x[i])) throw InputError("training features must be finite");
                });
            append_node(root);
            return;
        }

        prepare_root(root);

        std::deque<PlannedNode> plan;
        std::size_t live_plan_nodes = 0;
        std::size_t stacked_plan_refs = 0;
        constexpr std::size_t plan_budget = 96 * 1024 * 1024;
        const std::size_t per_plan_node =
            sizeof(PlannedNode) + std::size_t(d) * sizeof(Split) + std::size_t(k) * sizeof(Index);
        const std::size_t max_live_plan =
            std::max<std::size_t>(3, plan_budget / std::max<std::size_t>(1, per_plan_node));

        std::vector<Task> stack;
        if (entries >= 16384 && max_live_plan >= 3 && unique_best_feature(root.candidates) >= 0) {
            root.plan_index = 0;
            plan.push_back({std::move(root)});
            live_plan_nodes = 1;
            std::vector<int> init_wave{0};
            plan_wave(init_wave, plan, live_plan_nodes, max_live_plan);
            stack.push_back(std::move(plan[0].task));
            --live_plan_nodes;
            ++stacked_plan_refs;
        } else {
            stack.push_back(std::move(root));
        }

        while (!stack.empty()) {
            Task t = std::move(stack.back());
            stack.pop_back();
            const int t_plan_index = t.plan_index;
            if (t_plan_index >= 0) --stacked_plan_refs;
            const int node = append_node(t);
            if (t.candidates.empty()) {
                release_bin(t.bin_id);
                release_saved(t.saved_id);
                continue;
            }

            int known = t.known_constants;
            const int f = select_feature(t.candidates, known, order, constants, seed);
            if (f < 0) {
                release_bin(t.bin_id);
                release_saved(t.saved_id);
                continue;
            }
            if (t_plan_index >= 0 && plan[std::size_t(t_plan_index)].children >= 0) {
                const auto& prepared = plan[std::size_t(t_plan_index)];
                nodes[std::size_t(node)].threshold = prepared.threshold;
                nodes[std::size_t(node)].feature = f;
                for (int side : {1, 0}) {
                    auto& child = plan[std::size_t(prepared.children + side)].task;
                    child.parent = node;
                    child.known_constants = known;
                    if (child.plan_index >= 0) ++stacked_plan_refs;
                    stack.push_back(std::move(child));
                    if (live_plan_nodes > 0) --live_plan_nodes;
                }
                continue;
            }

            const Split split = t.candidates[std::size_t(f)];
            const int left = split.cut, right = t.size - left;
            if (split_gain(t, split, n) + eps < min_gain) {
                release_bin(t.bin_id);
                release_saved(t.saved_id);
                continue;
            }

            if (t.saved_id >= 0) {
                auto splits = std::move(saved_splits[std::size_t(t.saved_id)]);
                release_saved(t.saved_id);
                release_bin(t.bin_id);
                const SavedSplit* chosen = nullptr;
                for (const auto& s : splits) {
                    if (s.feature == f) { chosen = &s; break; }
                }
                nodes[std::size_t(node)].feature = f;
                nodes[std::size_t(node)].threshold = chosen->threshold;
                Task l{t.begin, left, t.depth + 1, known, node, true, chosen->left_total};
                Task r{t.begin + left, right, t.depth + 1, known, node, false, std::move(t.total)};
                for (int c = 0; c < k; ++c) r.total[std::size_t(c)] -= l.total[std::size_t(c)];
                l.prepare(d, max_depth, min_split, min_leaf);
                r.prepare(d, max_depth, min_split, min_leaf);
                stack.push_back(std::move(r));
                stack.push_back(std::move(l));
                continue;
            }

            if (bin_cols.empty() && t.size <= small_subtree_limit &&
                !is_last_active_level(t, max_depth, min_split, min_leaf)) {
                finish_small_subtree(t, node, f, known, split);
                continue;
            }

            Task l{t.begin, left, t.depth + 1, known, node, true, std::vector<Index>(std::size_t(k))};
            Task r{t.begin + left, right, t.depth + 1, known, node, false, std::move(t.total)};
            split_node_dfs(t, node, f, known, l, r);

            // Reclaim deque storage only when no planned nodes remain live or stacked.
            if (live_plan_nodes == 0 && stacked_plan_refs == 0 && !plan.empty()) plan.clear();

            // Exact mini-BFS tie re-entry: batch untied descendants of a resolved
            // tie back across CPU cores and Metal GPU with zero speculation.
            if (t.size >= mini_bfs_min_parent && plan.size() + 4 < 2000000u &&
                live_plan_nodes + 4 <= max_live_plan) {
                const bool l_ok = !l.candidates.empty() && l.saved_id < 0 &&
                                  l.size >= mini_bfs_min_child &&
                                  unique_best_feature(l.candidates) >= 0;
                const bool r_ok = !r.candidates.empty() && r.saved_id < 0 &&
                                  r.size >= mini_bfs_min_child &&
                                  unique_best_feature(r.candidates) >= 0;
                if (l_ok || r_ok) {
                    std::vector<int> mini_wave;
                    mini_wave.reserve(2);
                    int id_l = -1, id_r = -1;
                    if (l_ok) {
                        id_l = int(plan.size());
                        l.plan_index = id_l;
                        plan.push_back({std::move(l)});
                        ++live_plan_nodes;
                        mini_wave.push_back(id_l);
                    }
                    if (r_ok) {
                        id_r = int(plan.size());
                        r.plan_index = id_r;
                        plan.push_back({std::move(r)});
                        ++live_plan_nodes;
                        mini_wave.push_back(id_r);
                    }
                    plan_wave(mini_wave, plan, live_plan_nodes, max_live_plan);
                    if (id_l >= 0) {
                        l = std::move(plan[std::size_t(id_l)].task);
                        --live_plan_nodes;
                        if (l.plan_index >= 0) ++stacked_plan_refs;
                    }
                    if (id_r >= 0) {
                        r = std::move(plan[std::size_t(id_r)].task);
                        --live_plan_nodes;
                        if (r.plan_index >= 0) ++stacked_plan_refs;
                    }
                }
            }

            stack.push_back(std::move(r));
            stack.push_back(std::move(l));
        }
    }
};

PyObject* fit(PyObject*, PyObject* args) {
    PyObject *xobj, *yobj;
    int k, depth, minsplit, minleaf;
    unsigned seed;
    double gain;
    if (!PyArg_ParseTuple(args, "OOiiiiId", &xobj, &yobj, &k, &depth, &minsplit, &minleaf, &seed, &gain))
        return nullptr;
    Buffer x, y;
    if (!get_buffer(xobj, x, false, "X", DType::f32, 2) ||
        !get_buffer(yobj, y, false, "y", DType::i32, 1))
        return nullptr;
    if (x.dim(0) <= 0 || x.dim(1) <= 0 || x.dim(0) > INT_MAX || x.dim(1) > INT_MAX ||
        x.dim(0) != y.dim(0) || k < 1 || k > x.dim(0) || k > int(max_classes) ||
        depth < 0 || minsplit < 2 || minleaf < 1 || !(gain >= 0)) {
        PyErr_SetString(PyExc_ValueError, "invalid Metal tree dimensions or split controls");
        return nullptr;
    }
    if (!check_split_process()) return nullptr;
    std::unique_ptr<MetalTraining> model;
    std::exception_ptr error;
    bool absent = false;
    Py_BEGIN_ALLOW_THREADS
    @autoreleasepool {
        try {
            model = std::make_unique<MetalTraining>(
                x.data<const float>(), y.data<const Index>(),
                int(x.dim(0)), int(x.dim(1)), k, depth, minsplit, minleaf, seed, gain);
            model->run();
            if (!model->used_device() && !mlx_tree_metal_device()) absent = true;
        } catch (const NoDevice&) {
            absent = true;
        } catch (...) {
            error = std::current_exception();
        }
    }
    Py_END_ALLOW_THREADS
    if (error) return raise_exception(error);
    if (absent) Py_RETURN_NONE;
    return Py_BuildValue("y#y#i", reinterpret_cast<const char*>(model->nodes.data()),
                         Py_ssize_t(model->nodes.size() * sizeof(Node)),
                         reinterpret_cast<const char*>(model->counts.data()),
                         Py_ssize_t(model->counts.size() * sizeof(Index)), model->depth);
}

PyObject* available(PyObject*, PyObject*) {
    bool found;
    Py_BEGIN_ALLOW_THREADS
    @autoreleasepool { found = mlx_tree_metal_device() != nil; }
    Py_END_ALLOW_THREADS
    return PyBool_FromLong(found);
}

PyObject* ready(PyObject*, PyObject*) {
    return PyBool_FromLong(split_ready.load(std::memory_order_acquire));
}

PyObject* prepare_split(PyObject*, PyObject*) {
    if (!check_split_process()) return nullptr;
    try {
        const auto& startup = prepare_pipelines();
        if (startup.wait_for(std::chrono::seconds(0)) == std::future_status::ready && !startup.get())
            Py_RETURN_FALSE;
        Py_RETURN_TRUE;
    } catch (...) {
        return raise_exception(std::current_exception());
    }
}

PyMethodDef methods[] = {
    {"available", available, METH_NOARGS, "Check for a Metal device without compiling pipelines."},
    {"split_ready", ready, METH_NOARGS, "Check generic root readiness without starting Metal."},
    {"prepare_split", prepare_split, METH_NOARGS, "Prepare the generic Metal root asynchronously. Return False once device absence is known."},
    {"hist_ready", mlx_tree_hist_ready, METH_NOARGS, "Check histogram Metal readiness without starting Metal."},
    {"prepare_hist", mlx_tree_hist_prepare, METH_NOARGS, "Prepare the histogram Metal device asynchronously. Return False once device absence is known."},
    {"fit", fit, METH_VARARGS, "Build a tree with Metal split screening and double-precision certification."},
    {"fit_hist", mlx_tree_hist_fit, METH_VARARGS, "Build a tree on exact integer histograms."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_tree_fit_metal", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__tree_fit_metal() { return PyModule_Create(&module); }
