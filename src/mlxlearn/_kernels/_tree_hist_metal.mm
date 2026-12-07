// Exact CART histograms for small nonnegative integer features on Apple GPUs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "_tree_builder.h"

#include <chrono>
#include <future>
#include <unistd.h>

id<MTLDevice> mlx_tree_metal_device();
id<MTLLibrary> mlx_tree_library(id<MTLDevice>, const char *);

namespace {
using namespace mlx_tree;
using mlx_radius::Buffer;
using mlx_radius::DType;
using mlx_radius::RawVector;
using mlx_radius::get_buffer;
using mlx_radius::parallel_for;
using mlx_radius::raise_exception;

constexpr unsigned rows_per_tg = 1024u;
constexpr unsigned threads_per_tg = 256u;
constexpr std::size_t max_tg_uints = 4096u; // 16384 bytes
constexpr std::size_t max_batch_bytes = 64u * 1024u * 1024u;
constexpr std::size_t bfs_hist_budget = 128u * 1024u * 1024u;
constexpr std::size_t bfs_plan_budget = 96u * 1024u * 1024u;
constexpr int bfs_max_depth = 64;
constexpr std::size_t gpu_child_min_entries = 512u * 1024u;
constexpr std::size_t gpu_wave_min_entries = 512u * 1024u;
constexpr std::size_t gpu_dfs_min_entries = 512u * 1024u;
constexpr int part_chunk_min_rows = 16384;
constexpr std::size_t stack_hist_cap = 4096u;

const char *shader = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Params {
    uint rows;
    uint features;
    uint classes;
    uint bins;
    uint begin;
    uint tile;
    uint tile_shift;
    uint replicas;
};

struct BatchTile {
    uint begin;
    uint count;
    uint node_idx;
    uint pad;
};

template <bool root>
inline void histogram_core(device const float* x,
                           device uchar* packed,
                           device const int* y,
                           device const int* rows,
                           device atomic_uint* hist,
                           device atomic_uint* invalid,
                           constant Params& p,
                           threadgroup atomic_uint* local,
                           uint begin,
                           uint count,
                           ulong hist_offset,
                           uint feature_group,
                           uint tid,
                           uint simd) {
    const uint bc = p.bins * p.classes;
    const uint tile_cells = p.tile * bc;
    const uint total_local = p.replicas * tile_cells;
    for (uint k = tid; k < total_local; k += 256u) {
        atomic_store_explicit(local + k, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_feature = feature_group << p.tile_shift;
    const uint slot = tid & (p.tile - 1u);
    const uint feature = base_feature + slot;
    if (feature < p.features) {
        const uint rep = simd & (p.replicas - 1u);
        threadgroup atomic_uint* rep_local = local + rep * tile_cells + slot * bc;
        const uint row_stride = 256u >> p.tile_shift;
        const uint row_init = tid >> p.tile_shift;
        const bool joint = (bc <= 256u);
        if (root) {
            const float fbins = float(p.bins);
            for (uint i = row_init; i < count; i += row_stride) {
                const uint row = begin + i;
                const ulong offset = ulong(row) * p.features + feature;
                const float v = x[offset];
                const uint bits = as_type<uint>(v);
                const uint mag = bits & 0x7fffffffU;
                // Compare the round-trip bits so a nonzero subnormal cannot pass
                // as integer zero on hardware which flushes float arithmetic.
                if (!(v >= 0.0f && v < fbins) ||
                    (mag != 0u && as_type<uint>(float(uint(v))) != bits)) {
                    atomic_store_explicit(invalid, 1u, memory_order_relaxed);
                    continue;
                }
                const uint bin = mag != 0u ? uint(v) : 0u;
                const uint value = bin * p.classes + uint(y[row]);
                packed[offset] = uchar(joint ? value : bin);
                atomic_fetch_add_explicit(rep_local + value, 1u, memory_order_relaxed);
            }
        } else if (joint) {
            for (uint i = row_init; i < count; i += row_stride) {
                const uint row = uint(rows[begin + i]);
                const uint value = uint(packed[ulong(row) * p.features + feature]);
                atomic_fetch_add_explicit(rep_local + value, 1u, memory_order_relaxed);
            }
        } else {
            for (uint i = row_init; i < count; i += row_stride) {
                const uint row = uint(rows[begin + i]);
                const uint bin = uint(packed[ulong(row) * p.features + feature]);
                const uint value = bin * p.classes + uint(y[row]);
                atomic_fetch_add_explicit(rep_local + value, 1u, memory_order_relaxed);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong base_cell = hist_offset + ulong(base_feature) * bc;
    const uint valid_cells = min(p.tile, p.features - base_feature) * bc;
    if (p.replicas == 1u) {
        for (uint k = tid; k < valid_cells; k += 256u) {
            const uint sum = atomic_load_explicit(local + k, memory_order_relaxed);
            if (sum) {
                atomic_fetch_add_explicit(hist + base_cell + k, sum, memory_order_relaxed);
            }
        }
    } else {
        for (uint k = tid; k < valid_cells; k += 256u) {
            uint sum = 0u;
            for (uint r = 0u; r < p.replicas; ++r) {
                sum += atomic_load_explicit(local + r * tile_cells + k, memory_order_relaxed);
            }
            if (sum) {
                atomic_fetch_add_explicit(hist + base_cell + k, sum, memory_order_relaxed);
            }
        }
    }
}

#define HIST_ARGS device const float* x [[buffer(0)]], device uchar* packed [[buffer(1)]], \
    device const int* y [[buffer(2)]], device const int* rows [[buffer(3)]], \
    device atomic_uint* hist [[buffer(4)]], device atomic_uint* invalid [[buffer(5)]], \
    constant Params& p [[buffer(6)]], threadgroup atomic_uint* local [[threadgroup(0)]], \
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]]

kernel void pack_and_count(HIST_ARGS) {
    const uint first = group.y * 1024u;
    const uint count = min(1024u, p.rows - first);
    histogram_core<true>(x, packed, y, rows, hist, invalid, p, local,
                         first, count, 0ul, group.x, tid, simd);
}

kernel void count_rows(HIST_ARGS) {
    const uint first = group.y * 1024u;
    const uint count = min(1024u, p.rows - first);
    histogram_core<false>(x, packed, y, rows, hist, invalid, p, local,
                          p.begin + first, count, 0ul, group.x, tid, simd);
}

kernel void count_rows_batch(
    device const float* x [[buffer(0)]],
    device uchar* packed [[buffer(1)]],
    device const int* y [[buffer(2)]],
    device const int* rows [[buffer(3)]],
    device atomic_uint* hist [[buffer(4)]],
    device atomic_uint* invalid [[buffer(5)]],
    constant Params& p [[buffer(6)]],
    device const BatchTile* tiles [[buffer(7)]],
    threadgroup atomic_uint* local [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    const BatchTile bt = tiles[group.y];
    const ulong hist_offset = ulong(bt.node_idx) * ulong(p.features) * ulong(p.bins * p.classes);
    histogram_core<false>(x, packed, y, rows, hist, invalid, p, local,
                          bt.begin, bt.count, hist_offset, group.x, tid, simd);
}
)MSL";

struct KernelParams {
    std::uint32_t rows;
    std::uint32_t features;
    std::uint32_t classes;
    std::uint32_t bins;
    std::uint32_t begin;
    std::uint32_t tile;
    std::uint32_t tile_shift;
    std::uint32_t replicas;
};
static_assert(sizeof(KernelParams) == 32);

struct BatchTile {
    std::uint32_t begin;
    std::uint32_t count;
    std::uint32_t node_idx;
    std::uint32_t pad;
};
static_assert(sizeof(BatchTile) == 16);

struct TileConfig {
    unsigned tile;
    unsigned shift;
    unsigned replicas;
    std::size_t tg_bytes;
};

TileConfig choose_tile_config(int d, int bins, int classes) {
    const unsigned bc = unsigned(bins) * unsigned(classes);
    unsigned tile = 1u;
    unsigned shift = 0u;
    unsigned replicas = 1u;
    if (bc > 0u && bc < 2048u) {
        const unsigned max_tile = std::min(8u, unsigned(max_tg_uints / bc));
        while ((tile * 2u) <= max_tile && tile < unsigned(d)) {
            tile *= 2u;
            ++shift;
        }
        const unsigned budget = unsigned(max_tg_uints / (std::size_t(tile) * bc));
        while (replicas < 8u && (replicas * 2u) <= budget) {
            replicas *= 2u;
        }
    }
    const std::size_t raw = std::size_t(replicas) * tile * bc * sizeof(std::uint32_t);
    const std::size_t tg_bytes = (raw + 15u) & ~std::size_t(15u);
    return {tile, shift, replicas, tg_bytes};
}

struct HistDevice {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> root, child, child_batch;

    explicit HistDevice(id<MTLDevice> gpu) : device(gpu) {
        queue = [device newCommandQueue];
        if (!queue)
            throw std::runtime_error("Metal tree histogram device unavailable");
        auto library = mlx_tree_library(device, shader);
        auto pipeline = [&](NSString *name) {
            NSError *error = nil;
            auto fn = [library newFunctionWithName:name];
            auto p = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
            if (!p)
                throw std::runtime_error(error.localizedDescription.UTF8String
                                             ?: "Metal histogram compile error");
            return p;
        };
        root = pipeline(@"pack_and_count");
        child = pipeline(@"count_rows");
        child_batch = pipeline(@"count_rows_batch");
    }
};

std::atomic<bool> hist_is_ready{false};
std::atomic<HistDevice *> hist_device_ptr{nullptr};
std::atomic<pid_t> hist_process{0};

// Record the first histogram training process before entering Metal or starting
// its worker. All callers in that process publish the same PID.
bool check_hist_process() {
    const pid_t pid = getpid();
    pid_t expected = 0;
    if (!hist_process.compare_exchange_strong(expected, pid, std::memory_order_relaxed) &&
        expected != pid) {
        PyErr_SetString(PyExc_RuntimeError,
                        "DecisionTreeClassifier inherited Metal training after fork. "
                        "Use multiprocessing's 'spawn' start method for this operation.");
        return false;
    }
    return true;
}

using HistStartup = std::shared_future<HistDevice *>;
struct ReleaseHistStartup {
    void operator()(HistStartup *startup) const {
        // Only the parent can join its worker. A raw-forked child that exits
        // normally must avoid waiting on the disappeared thread.
        if (getpid() == hist_process.load(std::memory_order_relaxed))
            delete startup;
    }
};

const HistStartup &prepare_hist_device() {
    static const std::unique_ptr<HistStartup, ReleaseHistStartup> future{
        new HistStartup(std::async(std::launch::async, []() -> HistDevice * {
            @autoreleasepool {
                auto device = mlx_tree_metal_device();
                if (!device)
                    return nullptr;
                static HistDevice result(device);
                hist_device_ptr.store(&result, std::memory_order_release);
                hist_is_ready.store(true, std::memory_order_release);
                return &result;
            }
        }).share())};
    return *future;
}

HistDevice *get_hist_device() {
    if (auto *cached = hist_device_ptr.load(std::memory_order_acquire))
        return cached;
    return prepare_hist_device().get();
}

// Page-aligned zero-copy alias into caller-owned memory; falls back to copying
// if Metal rejects aliasing (e.g. read-only mapping or size limit).
id<MTLBuffer> borrow_buffer(id<MTLDevice> dev, const void *ptr, std::size_t size,
                            NSUInteger &offset) {
    const std::size_t page = std::size_t(getpagesize());
    const auto address = reinterpret_cast<std::uintptr_t>(ptr);
    offset = NSUInteger(address % page);
    const std::size_t length = (size + offset + page - 1u) / page * page;
    id<MTLBuffer> b = nil;
    if (length <= dev.maxBufferLength) {
        b = [dev newBufferWithBytesNoCopy:reinterpret_cast<void *>(address - offset)
                                   length:length
                                  options:MTLResourceStorageModeShared
                              deallocator:nil];
    }
    if (!b) {
        offset = 0;
        if (size > dev.maxBufferLength)
            throw std::bad_alloc();
        b = [dev newBufferWithBytes:ptr length:size options:MTLResourceStorageModeShared];
    }
    if (!b)
        throw std::bad_alloc();
    return b;
}

inline void count_and_validate_labels(const Index *y, int n, int classes,
                                      std::array<Index, 8> &total) {
    total.fill(0);
    if (classes == 2) {
        std::uint32_t bad = 0;
        int ones = 0;
        for (int i = 0; i < n; ++i) {
            const std::uint32_t v = std::uint32_t(y[i]);
            bad |= v;
            ones += int(v & 1u);
        }
        if (bad > 1u)
            throw InputError("invalid tree class index");
        total[0] = n - ones;
        total[1] = ones;
        return;
    }
    std::array<Index, 8> c0{}, c1{};
    const std::uint32_t k = std::uint32_t(classes);
    int i = 0;
    for (; i + 1 < n; i += 2) {
        const std::uint32_t v0 = std::uint32_t(y[i]);
        const std::uint32_t v1 = std::uint32_t(y[i + 1]);
        if (v0 >= k || v1 >= k)
            throw InputError("invalid tree class index");
        ++c0[v0];
        ++c1[v1];
    }
    if (i < n) {
        const std::uint32_t v = std::uint32_t(y[i]);
        if (v >= k)
            throw InputError("invalid tree class index");
        ++c0[v];
    }
    for (int c = 0; c < classes; ++c)
        total[c] = c0[c] + c1[c];
}

inline std::int64_t sum_squares(const std::array<Index, 8> &total, int classes) {
    std::int64_t sq = 0;
    for (int c = 0; c < classes; ++c) {
        const auto m = std::int64_t(total[c]);
        sq += m * m;
    }
    return sq;
}

inline void sub_hist_active(Index *large, const Index *small, int d, std::size_t bc,
                            const int *act, int na) {
    if (na == d) {
        const std::size_t total = std::size_t(d) * bc;
        for (std::size_t k = 0; k < total; ++k)
            large[k] -= small[k];
    } else {
        for (int a = 0; a < na; ++a) {
            const std::size_t off = std::size_t(act[a]) * bc;
            Index *lp = large + off;
            const Index *sp = small + off;
            for (std::size_t k = 0; k < bc; ++k)
                lp[k] -= sp[k];
        }
    }
}

inline void partition_serial(const unsigned char *bytes, int d, int f, int limit, int begin,
                             int wn, int nl, bool is_root, const Index *src, Index *dst) {
    Index *out_l = dst + begin;
    Index *out_r = dst + begin + nl;
    Index buf_l[256], buf_r[256];
    const unsigned char *col = bytes + f;
    const std::size_t stride = std::size_t(d);
    for (int j = 0; j < wn;) {
        const int step = std::min(256, wn - j);
        int bl = 0, br = 0;
        if (is_root) {
            const int base = begin + j;
            for (int t = 0; t < step; ++t) {
                const Index row = base + t;
                const unsigned g = col[std::size_t(row) * stride] <= limit;
                buf_l[bl] = row;
                buf_r[br] = row;
                bl += g;
                br += 1u - g;
            }
        } else {
            const Index *s = src + begin + j;
            for (int t = 0; t < step; ++t) {
                if (t + 8 < step)
                    __builtin_prefetch(col + std::size_t(s[t + 8]) * stride, 0, 1);
                const Index row = s[t];
                const unsigned g = col[std::size_t(row) * stride] <= limit;
                buf_l[bl] = row;
                buf_r[br] = row;
                bl += g;
                br += 1u - g;
            }
        }
        std::memcpy(out_l, buf_l, std::size_t(bl) * sizeof(Index));
        std::memcpy(out_r, buf_r, std::size_t(br) * sizeof(Index));
        out_l += bl;
        out_r += br;
        j += step;
    }
}

inline std::pair<int, bool> find_unique_best(const std::vector<Split> &candidates,
                                             const std::vector<int> &active) {
    double best_score = -std::numeric_limits<double>::infinity();
    int unique_f = -1;
    bool any_valid = false;
    for (int f : active) {
        const double s = candidates[f].score;
        if (s > best_score) {
            best_score = s;
            unique_f = f;
            any_valid = true;
        } else if (s == best_score && any_valid) {
            unique_f = -1;
        }
    }
    return {unique_f, any_valid};
}

struct Work {
    int begin = 0, n = 0, depth = 0;
    double impurity = 0.;
    std::int64_t squares = 0;
    bool is_terminal = false;
    std::array<Index, 8> total{};
    RawVector<Index> hist;
};

struct PlanNode {
    int begin = 0;
    int n = 0;
    int depth = 0;
    int children = -1; // Left child index within owning container; right is children + 1.
    int sub_idx = -1;  // When >= 0 (main plan only), subtree lives in subtrees[sub_idx].
    double threshold = -2.;
    double impurity = 0.;
    std::int64_t squares = 0;
    bool is_terminal = false;
    std::array<Index, 8> total{};
    std::vector<Split> candidates;
    std::vector<double> thresholds;
    std::vector<int> active;
    RawVector<Index> hist;
};

struct SplitJob {
    int parent_idx;
    int small_idx;
    int large_idx;
    int feature;
    int nl;
    int limit;
    bool small_active;
    bool large_active;
};

struct DfsFrame {
    int tree_idx = -1; // -1: main plan, >= 0: subtrees[tree_idx], -2: inline Work
    int node_idx = -1;
    int parent = -1;
    bool left = false;
    int known = 0;
    Work work;
};

class HistogramBuilder {
  public:
    HistogramBuilder(HistDevice &gpu, const float *x, const Index *labels, int n, int d,
                     int classes, int depth, int min_split, int min_leaf, unsigned seed,
                     double min_gain, int bins)
        : gpu(gpu), n(n), d(d), classes(classes), depth_limit(depth), min_split(min_split),
          min_leaf(min_leaf), bins(bins), bc(std::size_t(bins) * classes), joint(bc <= 256u),
          seed(seed), min_gain(min_gain), cells(std::size_t(d) * bc),
          tcfg(choose_tile_config(d, bins, classes)),
          workers(int(std::max(1u, std::thread::hardware_concurrency()))), y(labels), order(d),
          constants(d), dfs_candidates(d), dfs_thresholds(d) {
        const auto entries = std::size_t(n) * d;
        auto dev = gpu.device;
        if (entries > dev.maxBufferLength / sizeof(float) ||
            cells > dev.maxBufferLength / sizeof(Index))
            throw std::bad_alloc();
        xbuf = borrow_buffer(dev, x, entries * sizeof(float), x_offset);
        ybuf = borrow_buffer(dev, labels, std::size_t(n) * sizeof(Index), y_offset);
        coords = [dev newBufferWithLength:entries options:MTLResourceStorageModeShared];
        const std::size_t init_sum_bytes = std::min<std::size_t>(
            dev.maxBufferLength,
            std::max<std::size_t>(cells * sizeof(Index),
                                  std::min<std::size_t>(cells * sizeof(Index) * 16u, 1024u * 1024u)));
        sums = [dev newBufferWithLength:init_sum_bytes options:MTLResourceStorageModeShared];
        invalid = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if (!coords || !sums || !invalid)
            throw std::bad_alloc();
        bytes = static_cast<const unsigned char *>(coords.contents);
        std::iota(order.begin(), order.end(), 0);
    }

    bool build() {
        PlanNode root;
        root.begin = 0;
        root.n = n;
        root.depth = 0;
        count_and_validate_labels(y, n, classes, root.total);
        root.squares = sum_squares(root.total, classes);
        root.impurity = gini(root.squares, n);
        root.is_terminal = is_terminal_node(0, n, root.impurity);

        // Submit root pack_and_count and overlap host buffer setup with GPU execution.
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = submit_root();
            if (!root.is_terminal) {
                root.active.resize(d);
                std::iota(root.active.begin(), root.active.end(), 0);
                root.candidates.resize(d);
                root.thresholds.resize(d);
                root.hist = acquire_hist(free_hists);
                if (depth_limit >= 2 && n >= 2 * min_leaf)
                    ensure_row_buffers();
            }
            wait_cmd(cmd, "Metal root histogram command failed");
            xbuf = nil; // Subsequent passes read packed coordinates only.
            x_offset = 0;
            if (*static_cast<const std::uint32_t *>(invalid.contents))
                return false;
        }

        if (root.is_terminal) {
            append_node(root.n, 0, -1, false, root.impurity, root.total);
            return true;
        }

        // Copy root histogram from shared Metal buffer and score in one parallel pass.
        {
            const Index *src_hist = static_cast<const Index *>(sums.contents);
            Index *dst_hist = root.hist.data();
            const int chunks = std::min(d, std::max(1, workers * 2));
            const double est = double(cells) * 4.0 + double(d) * bins * classes * 3.0;
            parallel_for(chunks, workers, est, [&](std::size_t ch) {
                const int f_beg = int(ch * std::size_t(d) / std::size_t(chunks));
                const int f_end = int((ch + 1u) * std::size_t(d) / std::size_t(chunks));
                const std::size_t off = std::size_t(f_beg) * bc;
                std::memcpy(dst_hist + off, src_hist + off,
                            std::size_t(f_end - f_beg) * bc * sizeof(Index));
                score_range(dst_hist, root.total, root.squares, root.n, root.active.data(), f_beg,
                            f_end, root.candidates, root.thresholds);
            });
        }

        std::deque<PlanNode> plan;
        std::vector<std::vector<PlanNode>> subtrees;
        plan.push_back(std::move(root));
        build_bfs_waves(plan, subtrees);

        std::size_t planned_nodes = plan.size();
        for (const auto &st : subtrees)
            planned_nodes += st.size() > 0 ? st.size() - 1u : 0u;
        nodes.reserve(planned_nodes);
        counts.reserve(planned_nodes * std::size_t(classes));

        emit_preorder_dfs(plan, subtrees);
        return true;
    }

    std::vector<Node> nodes;
    std::vector<Index> counts;
    int depth = 0;

  private:
    bool is_terminal_node(int node_depth, int wn, double impurity) const {
        return node_depth >= depth_limit || wn < min_split || wn / 2 < min_leaf ||
               impurity <= eps;
    }

    int append_node(int wn, int node_depth, int parent, bool left, double impurity,
                    const std::array<Index, 8> &total) {
        if (nodes.size() >= std::size_t(INT_MAX))
            throw std::bad_alloc();
        const int id = int(nodes.size());
        nodes.push_back({-1, -1, -2, wn, -2., impurity});
        counts.insert(counts.end(), total.data(), total.data() + classes);
        depth = std::max(depth, node_depth);
        if (parent >= 0)
            (left ? nodes[parent].left : nodes[parent].right) = id;
        return id;
    }

    RawVector<Index> acquire_hist(std::vector<RawVector<Index>> &pool) const {
        if (!pool.empty()) {
            RawVector<Index> h = std::move(pool.back());
            pool.pop_back();
            return h;
        }
        RawVector<Index> h;
        h.resize(cells);
        return h;
    }

    void release_hist(RawVector<Index> &h, std::vector<RawVector<Index>> &pool) const {
        if (h.size() == cells)
            pool.push_back(std::move(h));
        else
            RawVector<Index>().swap(h);
    }

    void ensure_row_buffers() {
        if (ids[0])
            return;
        const std::size_t row_bytes = std::size_t(n) * sizeof(Index);
        ids[0] = [gpu.device newBufferWithLength:row_bytes options:MTLResourceStorageModeShared];
        ids[1] = [gpu.device newBufferWithLength:row_bytes options:MTLResourceStorageModeShared];
        if (!ids[0] || !ids[1])
            throw std::bad_alloc();
        row_ptr[0] = static_cast<Index *>(ids[0].contents);
        row_ptr[1] = static_cast<Index *>(ids[1].contents);
    }

    void reserve_buffer(id<MTLBuffer> __strong &buf, std::size_t bytes_needed) {
        if (buf && buf.length >= bytes_needed)
            return;
        if (bytes_needed > gpu.device.maxBufferLength)
            throw std::bad_alloc();
        const std::size_t grown =
            buf ? std::min<std::size_t>(gpu.device.maxBufferLength,
                                        std::max(bytes_needed, buf.length * 2u))
                : bytes_needed;
        buf = [gpu.device newBufferWithLength:grown options:MTLResourceStorageModeShared];
        if (!buf)
            throw std::bad_alloc();
    }

    KernelParams make_params(int wn, int begin) const {
        return {std::uint32_t(wn),          std::uint32_t(d),
                std::uint32_t(classes),     std::uint32_t(bins),
                std::uint32_t(begin),       std::uint32_t(tcfg.tile),
                std::uint32_t(tcfg.shift),  std::uint32_t(tcfg.replicas)};
    }

    static void wait_cmd(id<MTLCommandBuffer> cmd, const char *fallback_msg) {
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: fallback_msg);
    }

    id<MTLCommandBuffer> submit_root() {
        const auto p = make_params(n, 0);
        const std::size_t sum_bytes = cells * sizeof(Index);
        auto cmd = [gpu.queue commandBuffer];
        auto clear = [cmd blitCommandEncoder];
        if (!cmd || !clear)
            throw std::runtime_error("Metal histogram command encoding failed");
        [clear fillBuffer:sums range:NSMakeRange(0, sum_bytes) value:0];
        [clear fillBuffer:invalid range:NSMakeRange(0, 4) value:0];
        [clear endEncoding];
        auto enc = [cmd computeCommandEncoder];
        if (!enc)
            throw std::runtime_error("Metal histogram compute encoding failed");
        [enc setComputePipelineState:gpu.root];
        [enc setBuffer:xbuf offset:x_offset atIndex:0];
        [enc setBuffer:coords offset:0 atIndex:1];
        [enc setBuffer:ybuf offset:y_offset atIndex:2];
        [enc setBuffer:coords offset:0 atIndex:3]; // Unused when root == true.
        [enc setBuffer:sums offset:0 atIndex:4];
        [enc setBuffer:invalid offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc setThreadgroupMemoryLength:tcfg.tg_bytes atIndex:0];
        const std::size_t ftiles = (std::size_t(d) + tcfg.tile - 1u) >> tcfg.shift;
        const std::size_t rtiles = (std::size_t(n) + rows_per_tg - 1u) / rows_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(ftiles, rtiles, 1)
            threadsPerThreadgroup:MTLSizeMake(threads_per_tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        return cmd;
    }

    id<MTLCommandBuffer> submit_batch(const std::deque<PlanNode> &plan,
                                      const std::vector<SplitJob> &jobs,
                                      const std::vector<int> &gpu_indices,
                                      std::size_t batch_beg, std::size_t batch_end,
                                      id<MTLBuffer> row_buf) {
        const std::size_t batch_n = batch_end - batch_beg;
        const std::size_t sum_bytes = batch_n * cells * sizeof(Index);
        reserve_buffer(sums, sum_bytes);

        host_tiles.clear();
        for (std::size_t bi = 0; bi < batch_n; ++bi) {
            const PlanNode &sm = plan[jobs[gpu_indices[batch_beg + bi]].small_idx];
            const std::uint32_t rtiles =
                std::uint32_t((std::size_t(sm.n) + rows_per_tg - 1u) / rows_per_tg);
            for (std::uint32_t rt = 0; rt < rtiles; ++rt) {
                const std::uint32_t first = rt * rows_per_tg;
                const std::uint32_t cnt =
                    std::min<std::uint32_t>(rows_per_tg, std::uint32_t(sm.n) - first);
                host_tiles.push_back({std::uint32_t(sm.begin) + first, cnt, std::uint32_t(bi), 0u});
            }
        }
        const std::size_t tile_bytes = host_tiles.size() * sizeof(BatchTile);
        reserve_buffer(batch_tiles_buf, tile_bytes);
        std::memcpy(batch_tiles_buf.contents, host_tiles.data(), tile_bytes);

        const auto p = make_params(0, 0);
        auto cmd = [gpu.queue commandBuffer];
        auto clear = [cmd blitCommandEncoder];
        if (!cmd || !clear)
            throw std::runtime_error("Metal batch histogram command encoding failed");
        [clear fillBuffer:sums range:NSMakeRange(0, sum_bytes) value:0];
        [clear endEncoding];
        auto enc = [cmd computeCommandEncoder];
        if (!enc)
            throw std::runtime_error("Metal batch histogram compute encoding failed");
        [enc setComputePipelineState:gpu.child_batch];
        [enc setBuffer:coords offset:0 atIndex:0];
        [enc setBuffer:coords offset:0 atIndex:1];
        [enc setBuffer:ybuf offset:y_offset atIndex:2];
        [enc setBuffer:row_buf offset:0 atIndex:3];
        [enc setBuffer:sums offset:0 atIndex:4];
        [enc setBuffer:invalid offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc setBuffer:batch_tiles_buf offset:0 atIndex:7];
        [enc setThreadgroupMemoryLength:tcfg.tg_bytes atIndex:0];
        const std::size_t ftiles = (std::size_t(d) + tcfg.tile - 1u) >> tcfg.shift;
        [enc dispatchThreadgroups:MTLSizeMake(ftiles, host_tiles.size(), 1)
            threadsPerThreadgroup:MTLSizeMake(threads_per_tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        return cmd;
    }

    const Index *gpu_hist_single(int begin, int wn, id<MTLBuffer> row_buf) {
        const std::size_t sum_bytes = cells * sizeof(Index);
        reserve_buffer(sums, sum_bytes);
        const auto p = make_params(wn, begin);
        auto cmd = [gpu.queue commandBuffer];
        auto clear = [cmd blitCommandEncoder];
        if (!cmd || !clear)
            throw std::runtime_error("Metal child histogram command encoding failed");
        [clear fillBuffer:sums range:NSMakeRange(0, sum_bytes) value:0];
        [clear endEncoding];
        auto enc = [cmd computeCommandEncoder];
        if (!enc)
            throw std::runtime_error("Metal child histogram compute encoding failed");
        [enc setComputePipelineState:gpu.child];
        [enc setBuffer:coords offset:0 atIndex:0];
        [enc setBuffer:coords offset:0 atIndex:1];
        [enc setBuffer:ybuf offset:y_offset atIndex:2];
        [enc setBuffer:row_buf offset:0 atIndex:3];
        [enc setBuffer:sums offset:0 atIndex:4];
        [enc setBuffer:invalid offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc setThreadgroupMemoryLength:tcfg.tg_bytes atIndex:0];
        const std::size_t ftiles = (std::size_t(d) + tcfg.tile - 1u) >> tcfg.shift;
        const std::size_t rtiles = (std::size_t(wn) + rows_per_tg - 1u) / rows_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(ftiles, rtiles, 1)
            threadsPerThreadgroup:MTLSizeMake(threads_per_tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        wait_cmd(cmd, "Metal child histogram command failed");
        return static_cast<const Index *>(sums.contents);
    }

    void cpu_hist_node(int begin, int wn, const Index *rows, const int *act, int na,
                       Index *dst_hist) const {
        const int end = begin + wn;
        const std::size_t stride = std::size_t(d);
        const std::size_t bc_sz = bc;
        if (na == d) {
            std::memset(dst_hist, 0, cells * sizeof(Index));
            const int f4 = d & ~3;
            const std::size_t bc4 = bc_sz * 4u;
            if (joint) {
                for (int i = begin; i < end; ++i) {
                    if (i + 4 < end)
                        __builtin_prefetch(bytes + std::size_t(rows[i + 4]) * stride, 0, 1);
                    const auto *v = bytes + std::size_t(rows[i]) * stride;
                    Index *dst = dst_hist;
                    for (int f = 0; f < f4; f += 4, dst += bc4) {
                        ++dst[v[f]];
                        ++dst[bc_sz + v[f + 1]];
                        ++dst[2u * bc_sz + v[f + 2]];
                        ++dst[3u * bc_sz + v[f + 3]];
                    }
                    for (int f = f4; f < d; ++f, dst += bc_sz)
                        ++dst[v[f]];
                }
            } else {
                const std::size_t k = std::size_t(classes);
                for (int i = begin; i < end; ++i) {
                    if (i + 4 < end)
                        __builtin_prefetch(bytes + std::size_t(rows[i + 4]) * stride, 0, 1);
                    const int row = rows[i];
                    const std::size_t label = std::size_t(y[row]);
                    const auto *v = bytes + std::size_t(row) * stride;
                    Index *dst = dst_hist;
                    for (int f = 0; f < f4; f += 4, dst += bc4) {
                        ++dst[std::size_t(v[f]) * k + label];
                        ++dst[bc_sz + std::size_t(v[f + 1]) * k + label];
                        ++dst[2u * bc_sz + std::size_t(v[f + 2]) * k + label];
                        ++dst[3u * bc_sz + std::size_t(v[f + 3]) * k + label];
                    }
                    for (int f = f4; f < d; ++f, dst += bc_sz)
                        ++dst[std::size_t(v[f]) * k + label];
                }
            }
            return;
        }
        for (int a = 0; a < na; ++a)
            std::memset(dst_hist + std::size_t(act[a]) * bc_sz, 0, bc_sz * sizeof(Index));
        if (joint) {
            const int a4 = na & ~3;
            for (int i = begin; i < end; ++i) {
                if (i + 4 < end)
                    __builtin_prefetch(bytes + std::size_t(rows[i + 4]) * stride, 0, 1);
                const auto *v = bytes + std::size_t(rows[i]) * stride;
                for (int a = 0; a < a4; a += 4) {
                    const int f0 = act[a], f1 = act[a + 1], f2 = act[a + 2], f3 = act[a + 3];
                    ++dst_hist[std::size_t(f0) * bc_sz + v[f0]];
                    ++dst_hist[std::size_t(f1) * bc_sz + v[f1]];
                    ++dst_hist[std::size_t(f2) * bc_sz + v[f2]];
                    ++dst_hist[std::size_t(f3) * bc_sz + v[f3]];
                }
                for (int a = a4; a < na; ++a) {
                    const int f = act[a];
                    ++dst_hist[std::size_t(f) * bc_sz + v[f]];
                }
            }
        } else {
            const std::size_t k = std::size_t(classes);
            for (int i = begin; i < end; ++i) {
                if (i + 4 < end)
                    __builtin_prefetch(bytes + std::size_t(rows[i + 4]) * stride, 0, 1);
                const int row = rows[i];
                const std::size_t label = std::size_t(y[row]);
                const auto *v = bytes + std::size_t(row) * stride;
                for (int a = 0; a < na; ++a) {
                    const int f = act[a];
                    ++dst_hist[std::size_t(f) * bc_sz + std::size_t(v[f]) * k + label];
                }
            }
        }
    }

    // Division-free screening sharing `node_bound` across features of the same node.
    // Constant detection (`bucket == wn -> cut = -1`) precedes the bound check so
    // `select_feature` always consumes identical draws and records exact constants;
    // any feature tying or beating `node_best` clears `node_bound` with margin.
    inline void score_binary(const Index *hist_base, const std::array<Index, 8> &total, int wn,
                             double error, int f, double &node_bound, double &node_best,
                             Split &out_split, double &out_thr) const {
        const Index *h = hist_base + std::size_t(f) * bc;
        const std::int64_t t0 = total[0], t1 = total[1];
        const std::int64_t n64 = wn;
        double bound = node_bound;
        std::int64_t l0 = 0;
        int p = 0, best_bin = -1;
        bool is_const = false;
        Split best;
        const int max_p = wn - min_leaf;
        for (int b = 0; b < bins; ++b) {
            const int m0 = h[b * 2];
            const int m1 = h[b * 2 + 1];
            const int bucket = m0 + m1;
            if (!bucket)
                continue;
            if (bucket == wn) {
                is_const = true;
                break;
            }
            l0 += m0;
            p += bucket;
            if (p > max_p)
                break;
            if (p < min_leaf)
                continue;
            const int q = wn - p;
            const double dval = double(n64 * l0 - std::int64_t(p) * t0);
            const double sq = dval * dval;
            const double den = double(p) * double(q);
            if (__builtin_expect(sq < bound * den, 1))
                continue;
            const std::int64_t l1 = p - l0, r0 = t0 - l0, r1 = t1 - l1;
            const double li = gini(l0 * l0 + l1 * l1, p);
            const double ri = gini(r0 * r0 + r1 * r1, q);
            const double proxy = std::fma(-double(q), ri, -p * li);
            if (proxy > best.score) {
                best = {proxy, p, li, ri};
                best_bin = b;
                if (proxy > node_best) {
                    node_best = proxy;
                    bound = sq / den - error;
                    node_bound = bound;
                }
            }
        }
        if (is_const)
            best.cut = -1;
        if (best_bin >= 0) {
            int next = best_bin + 1;
            while ((h[next * 2] | h[next * 2 + 1]) == 0)
                ++next;
            out_thr = (best_bin + next) * 0.5;
        }
        out_split = best;
    }

    template <int fixed_classes>
    inline void score_general(const Index *hist_base, const std::array<Index, 8> &total,
                              std::int64_t parent_rsq, int wn, double error, int f,
                              double &node_bound, double &node_best, Split &out_split,
                              double &out_thr) const {
        const int K = fixed_classes ? fixed_classes : this->classes;
        const Index *h = hist_base + std::size_t(f) * bc;
        std::array<Index, 8> lc{};
        std::int64_t lsq = 0, rsq = parent_rsq;
        double bound = node_bound;
        int p = 0, best_bin = -1;
        bool is_const = false;
        Split best;
        const int max_p = wn - min_leaf;
        for (int b = 0; b < bins; ++b) {
            const Index *hb = h + b * K;
            int bucket = 0;
            for (int c = 0; c < K; ++c)
                bucket += hb[c];
            if (!bucket)
                continue;
            if (bucket == wn) {
                is_const = true;
                break;
            }
            p += bucket;
            if (p > max_p)
                break;
            for (int c = 0; c < K; ++c) {
                const auto m = std::int64_t(hb[c]);
                lsq += m * (2LL * lc[c] + m);
                rsq -= m * (2LL * (total[c] - lc[c]) - m);
                lc[c] += Index(m);
            }
            if (p < min_leaf)
                continue;
            const int q = wn - p;
            const double num = double(q) * double(lsq) + double(p) * double(rsq);
            const double den = double(p) * double(q);
            if (__builtin_expect(num < bound * den, 1))
                continue;
            const double li = gini(lsq, p);
            const double ri = gini(rsq, q);
            const double proxy = std::fma(-double(q), ri, -p * li);
            if (proxy > best.score) {
                best = {proxy, p, li, ri};
                best_bin = b;
                if (proxy > node_best) {
                    node_best = proxy;
                    bound = num / den - error;
                    node_bound = bound;
                }
            }
        }
        if (is_const)
            best.cut = -1;
        if (best_bin >= 0) {
            int next = best_bin + 1;
            for (;;) {
                const Index *hn = h + next * K;
                Index any = 0;
                for (int c = 0; c < K; ++c)
                    any |= hn[c];
                if (any)
                    break;
                ++next;
            }
            out_thr = (best_bin + next) * 0.5;
        }
        out_split = best;
    }

    void score_range(const Index *hist_base, const std::array<Index, 8> &total,
                     std::int64_t parent_rsq, int wn, const int *act, int a_beg, int a_end,
                     std::vector<Split> &cands, std::vector<double> &thrs) const {
        double node_bound = -1.0;
        double node_best = -std::numeric_limits<double>::infinity();
        if (classes == 2) {
            const double error = 64.0 * eps * double(wn) * double(wn);
            for (int a = a_beg; a < a_end; ++a) {
                const int f = act[a];
                score_binary(hist_base, total, wn, error, f, node_bound, node_best, cands[f],
                             thrs[f]);
            }
            return;
        }
        const double error = 64.0 * eps * double(wn);
        if (classes == 3) {
            for (int a = a_beg; a < a_end; ++a) {
                const int f = act[a];
                score_general<3>(hist_base, total, parent_rsq, wn, error, f, node_bound, node_best,
                                 cands[f], thrs[f]);
            }
        } else if (classes == 4) {
            for (int a = a_beg; a < a_end; ++a) {
                const int f = act[a];
                score_general<4>(hist_base, total, parent_rsq, wn, error, f, node_bound, node_best,
                                 cands[f], thrs[f]);
            }
        } else if (classes == 8) {
            for (int a = a_beg; a < a_end; ++a) {
                const int f = act[a];
                score_general<8>(hist_base, total, parent_rsq, wn, error, f, node_bound, node_best,
                                 cands[f], thrs[f]);
            }
        } else {
            for (int a = a_beg; a < a_end; ++a) {
                const int f = act[a];
                score_general<0>(hist_base, total, parent_rsq, wn, error, f, node_bound, node_best,
                                 cands[f], thrs[f]);
            }
        }
    }

    void partition_single_parallel(int begin, int wn, int f, int nl, int limit, bool is_root,
                                   const Index *src, Index *dst) {
        if (wn < part_chunk_min_rows || workers <= 1) {
            partition_serial(bytes, d, f, limit, begin, wn, nl, is_root, src, dst);
            return;
        }
        if (flags.empty())
            flags.resize(n);
        const int target_chunks = std::min(workers * 2, std::max(2, wn / 4096));
        std::array<int, 128> left_cnt{}, lo_off{}, hi_off{};
        const int n_chunks = std::min(target_chunks, int(left_cnt.size()));
        const unsigned char *col = bytes + f;
        const std::size_t stride = std::size_t(d);
        unsigned char *fl = flags.data();

        parallel_for(n_chunks, workers, double(wn) * 6.0, [&](std::size_t c) {
            const int cb = begin + int(c * std::size_t(wn) / std::size_t(n_chunks));
            const int ce = begin + int((c + 1u) * std::size_t(wn) / std::size_t(n_chunks));
            int lc = 0;
            if (is_root) {
                for (int j = cb; j < ce; ++j) {
                    const unsigned char g = col[std::size_t(j) * stride] <= limit;
                    fl[j] = g;
                    lc += g;
                }
            } else {
                for (int j = cb; j < ce; ++j) {
                    if (j + 8 < ce)
                        __builtin_prefetch(col + std::size_t(src[j + 8]) * stride, 0, 1);
                    const unsigned char g = col[std::size_t(src[j]) * stride] <= limit;
                    fl[j] = g;
                    lc += g;
                }
            }
            left_cnt[c] = lc;
        });

        int lp = begin, rp = begin + nl;
        for (int c = 0; c < n_chunks; ++c) {
            const int cb = begin + int(std::size_t(c) * std::size_t(wn) / std::size_t(n_chunks));
            const int ce =
                begin + int(std::size_t(c + 1) * std::size_t(wn) / std::size_t(n_chunks));
            lo_off[c] = lp;
            hi_off[c] = rp;
            lp += left_cnt[c];
            rp += (ce - cb) - left_cnt[c];
        }

        parallel_for(n_chunks, workers, double(wn) * 4.0, [&](std::size_t c) {
            const int cb = begin + int(c * std::size_t(wn) / std::size_t(n_chunks));
            const int ce = begin + int((c + 1u) * std::size_t(wn) / std::size_t(n_chunks));
            Index *out_l = dst + lo_off[c];
            Index *out_r = dst + hi_off[c];
            Index buf_l[256], buf_r[256];
            for (int j = cb; j < ce;) {
                const int step = std::min(256, ce - j);
                int bl = 0, br = 0;
                if (is_root) {
                    for (int t = 0; t < step; ++t) {
                        const Index row = j + t;
                        const unsigned g = fl[row];
                        buf_l[bl] = row;
                        buf_r[br] = row;
                        bl += g;
                        br += 1u - g;
                    }
                } else {
                    for (int t = 0; t < step; ++t) {
                        const Index row = src[j + t];
                        const unsigned g = fl[j + t];
                        buf_l[bl] = row;
                        buf_r[br] = row;
                        bl += g;
                        br += 1u - g;
                    }
                }
                std::memcpy(out_l, buf_l, std::size_t(bl) * sizeof(Index));
                std::memcpy(out_r, buf_r, std::size_t(br) * sizeof(Index));
                out_l += bl;
                out_r += br;
                j += step;
            }
        });
    }

    void partition_wave(const std::deque<PlanNode> &plan, const std::vector<SplitJob> &jobs,
                        int wdepth) {
        const bool is_root = (wdepth == 0);
        const Index *src = row_ptr[wdepth & 1];
        Index *dst = row_ptr[(wdepth + 1) & 1];
        std::size_t total_rows = 0;
        int max_rows = 0;
        for (const auto &job : jobs) {
            const int wn = plan[job.parent_idx].n;
            total_rows += std::size_t(wn);
            if (wn > max_rows)
                max_rows = wn;
        }
        if (jobs.size() >= std::size_t(workers) || max_rows < part_chunk_min_rows || workers <= 1) {
            parallel_for(jobs.size(), workers, double(total_rows) * 8.0, [&](std::size_t ji) {
                const auto &job = jobs[ji];
                const PlanNode &p = plan[job.parent_idx];
                partition_serial(bytes, d, job.feature, job.limit, p.begin, p.n, job.nl, is_root,
                                 src, dst);
            });
            return;
        }
        if (jobs.size() == 1) {
            const auto &job = jobs[0];
            const PlanNode &p = plan[job.parent_idx];
            partition_single_parallel(p.begin, p.n, job.feature, job.nl, job.limit, is_root, src,
                                      dst);
            return;
        }
        if (flags.empty())
            flags.resize(n);
        struct Chunk {
            int job_idx;
            int cb;
            int ce;
            int lo;
            int hi;
            int lc;
            bool whole;
        };
        const int target_chunk = std::max(4096, int(total_rows / std::size_t(workers * 2)));
        std::vector<Chunk> chunks;
        std::vector<std::pair<int, int>> job_chunk_span(jobs.size(), {0, 0});
        chunks.reserve(jobs.size() + total_rows / std::size_t(target_chunk) + 1u);
        for (std::size_t ji = 0; ji < jobs.size(); ++ji) {
            const PlanNode &p = plan[jobs[ji].parent_idx];
            if (p.n < part_chunk_min_rows) {
                chunks.push_back({int(ji), p.begin, p.begin + p.n, 0, 0, 0, true});
            } else {
                const int nc = std::max(2, (p.n + target_chunk - 1) / target_chunk);
                const int start = int(chunks.size());
                for (int c = 0; c < nc; ++c) {
                    const int cb =
                        p.begin + int(std::size_t(c) * std::size_t(p.n) / std::size_t(nc));
                    const int ce =
                        p.begin + int(std::size_t(c + 1) * std::size_t(p.n) / std::size_t(nc));
                    chunks.push_back({int(ji), cb, ce, 0, 0, 0, false});
                }
                job_chunk_span[ji] = {start, nc};
            }
        }
        const std::size_t stride = std::size_t(d);
        unsigned char *fl = flags.data();
        parallel_for(chunks.size(), workers, double(total_rows) * 6.0, [&](std::size_t ci) {
            Chunk &ch = chunks[ci];
            const auto &job = jobs[ch.job_idx];
            const PlanNode &p = plan[job.parent_idx];
            if (ch.whole) {
                partition_serial(bytes, d, job.feature, job.limit, p.begin, p.n, job.nl, is_root,
                                 src, dst);
                return;
            }
            const unsigned char *col = bytes + job.feature;
            const int lim = job.limit;
            int lc = 0;
            for (int j = ch.cb; j < ch.ce; ++j) {
                if (j + 8 < ch.ce)
                    __builtin_prefetch(col + std::size_t(src[j + 8]) * stride, 0, 1);
                const unsigned char g = col[std::size_t(src[j]) * stride] <= lim;
                fl[j] = g;
                lc += g;
            }
            ch.lc = lc;
        });

        std::vector<int> scatter_ids;
        scatter_ids.reserve(chunks.size());
        for (std::size_t ji = 0; ji < jobs.size(); ++ji) {
            const auto [start, nc] = job_chunk_span[ji];
            if (nc == 0)
                continue;
            const PlanNode &p = plan[jobs[ji].parent_idx];
            int lp = p.begin, rp = p.begin + jobs[ji].nl;
            for (int c = 0; c < nc; ++c) {
                Chunk &ch = chunks[start + c];
                ch.lo = lp;
                ch.hi = rp;
                lp += ch.lc;
                rp += (ch.ce - ch.cb) - ch.lc;
                scatter_ids.push_back(start + c);
            }
        }
        parallel_for(scatter_ids.size(), workers, double(total_rows) * 4.0, [&](std::size_t si) {
            const Chunk &ch = chunks[scatter_ids[si]];
            Index *out_l = dst + ch.lo;
            Index *out_r = dst + ch.hi;
            Index buf_l[256], buf_r[256];
            for (int j = ch.cb; j < ch.ce;) {
                const int step = std::min(256, ch.ce - j);
                int bl = 0, br = 0;
                for (int t = 0; t < step; ++t) {
                    const Index row = src[j + t];
                    const unsigned g = fl[j + t];
                    buf_l[bl] = row;
                    buf_r[br] = row;
                    bl += g;
                    br += 1u - g;
                }
                std::memcpy(out_l, buf_l, std::size_t(bl) * sizeof(Index));
                std::memcpy(out_r, buf_r, std::size_t(br) * sizeof(Index));
                out_l += bl;
                out_r += br;
                j += step;
            }
        });
    }

    void finish_gpu_batch(std::deque<PlanNode> &plan, const std::vector<SplitJob> &jobs,
                          const std::vector<int> &gpu_indices, std::size_t batch_beg,
                          std::size_t batch_end) {
        const std::size_t batch_n = batch_end - batch_beg;
        const Index *gpu_base = static_cast<const Index *>(sums.contents);
        for (std::size_t bi = 0; bi < batch_n; ++bi) {
            const auto &job = jobs[gpu_indices[batch_beg + bi]];
            if (job.large_active)
                plan[job.large_idx].hist = std::move(plan[job.parent_idx].hist);
        }
        const int per_job =
            batch_n >= std::size_t(workers)
                ? 1
                : std::min(d, std::max(1, (workers * 2) / int(batch_n)));
        const std::size_t n_tasks = batch_n * std::size_t(per_job);
        const double est =
            double(batch_n) * (double(cells) * 4.0 + double(d) * bins * classes * 3.0);
        parallel_for(n_tasks, workers, est, [&](std::size_t task) {
            const std::size_t bi = task / std::size_t(per_job);
            const int ch = int(task % std::size_t(per_job));
            const auto &job = jobs[gpu_indices[batch_beg + bi]];
            PlanNode &sm = plan[job.small_idx];
            PlanNode &lg = plan[job.large_idx];
            const auto &act = job.small_active ? sm.active : lg.active;
            const int na = int(act.size());
            const int a_beg = int(std::size_t(ch) * std::size_t(na) / std::size_t(per_job));
            const int a_end = int(std::size_t(ch + 1) * std::size_t(na) / std::size_t(per_job));
            if (a_beg >= a_end)
                return;
            const Index *gh = gpu_base + bi * cells;
            if (job.small_active) {
                Index *sh = sm.hist.data();
                if (na == d) {
                    const std::size_t off = std::size_t(a_beg) * bc;
                    std::memcpy(sh + off, gh + off,
                                std::size_t(a_end - a_beg) * bc * sizeof(Index));
                } else {
                    for (int a = a_beg; a < a_end; ++a) {
                        const std::size_t off = std::size_t(act[a]) * bc;
                        std::memcpy(sh + off, gh + off, bc * sizeof(Index));
                    }
                }
                score_range(sh, sm.total, sm.squares, sm.n, act.data(), a_beg, a_end,
                            sm.candidates, sm.thresholds);
            }
            if (job.large_active) {
                Index *lh = lg.hist.data();
                if (na == d) {
                    const std::size_t off = std::size_t(a_beg) * bc;
                    const std::size_t len = std::size_t(a_end - a_beg) * bc;
                    Index *lp = lh + off;
                    const Index *gp = gh + off;
                    for (std::size_t k = 0; k < len; ++k)
                        lp[k] -= gp[k];
                } else {
                    for (int a = a_beg; a < a_end; ++a) {
                        const std::size_t off = std::size_t(act[a]) * bc;
                        Index *lp = lh + off;
                        const Index *gp = gh + off;
                        for (std::size_t k = 0; k < bc; ++k)
                            lp[k] -= gp[k];
                    }
                }
                score_range(lh, lg.total, lg.squares, lg.n, act.data(), a_beg, a_end,
                            lg.candidates, lg.thresholds);
            }
        });
    }

    void run_cpu_jobs(std::deque<PlanNode> &plan, const std::vector<SplitJob> &jobs,
                      const std::vector<int> &cpu_indices, int wdepth, bool fuse_partition) {
        if (cpu_indices.empty())
            return;
        const bool is_root = (wdepth == 0);
        const Index *src_rows = row_ptr[wdepth & 1];
        Index *dst_rows = row_ptr[(wdepth + 1) & 1];
        std::size_t total_entries = 0;
        for (int ji : cpu_indices) {
            const auto &job = jobs[ji];
            const PlanNode &sm = plan[job.small_idx];
            const auto &act = job.small_active ? sm.active : plan[job.large_idx].active;
            total_entries += std::size_t(sm.n) * act.size();
        }
        const double est =
            double(total_entries) * 3.0 + double(cpu_indices.size()) * double(cells) * 4.0;
        parallel_for(cpu_indices.size(), workers, est, [&](std::size_t ci) {
            const auto &job = jobs[cpu_indices[ci]];
            PlanNode &parent = plan[job.parent_idx];
            PlanNode &sm = plan[job.small_idx];
            PlanNode &lg = plan[job.large_idx];
            if (fuse_partition) {
                partition_serial(bytes, d, job.feature, job.limit, parent.begin, parent.n, job.nl,
                                 is_root, src_rows, dst_rows);
            }
            const auto &act = job.small_active ? sm.active : lg.active;
            const int na = int(act.size());

            alignas(64) Index stack_buf[stack_hist_cap];
            RawVector<Index> heap_buf;
            Index *sh = nullptr;
            if (job.small_active) {
                sh = sm.hist.data();
            } else if (cells <= stack_hist_cap) {
                sh = stack_buf;
            } else {
                heap_buf.resize(cells);
                sh = heap_buf.data();
            }
            cpu_hist_node(sm.begin, sm.n, dst_rows, act.data(), na, sh);
            if (job.large_active) {
                lg.hist = std::move(parent.hist);
                sub_hist_active(lg.hist.data(), sh, d, bc, act.data(), na);
            }
            if (job.small_active) {
                score_range(sh, sm.total, sm.squares, sm.n, act.data(), 0, na, sm.candidates,
                            sm.thresholds);
            }
            if (job.large_active) {
                score_range(lg.hist.data(), lg.total, lg.squares, lg.n, act.data(), 0, na,
                            lg.candidates, lg.thresholds);
            }
        });
    }

    // Expand an entire untied CPU subtree on a single worker thread with an explicit
    // small-first stack, keeping row slices and O(depth) recycled histograms in L1D.
    void expand_subtree_local(std::vector<PlanNode> &sub, std::size_t max_sub_nodes,
                              std::size_t max_sub_hist_bytes) const {
        const std::size_t hist_bytes = cells * sizeof(Index);
        std::vector<RawVector<Index>> local_pool;
        local_pool.reserve(16);
        std::vector<int> local_stack;
        local_stack.reserve(32);
        local_stack.push_back(0);
        std::vector<int> child_active;
        child_active.reserve(d);
        alignas(64) Index stack_buf[stack_hist_cap];
        RawVector<Index> heap_buf;
        std::size_t retained = 0;

        while (!local_stack.empty()) {
            const int pid = local_stack.back();
            local_stack.pop_back();

            auto [unique_f, any_valid] = find_unique_best(sub[pid].candidates, sub[pid].active);
            if (!any_valid) {
                release_hist(sub[pid].hist, local_pool);
                std::vector<double>().swap(sub[pid].thresholds);
                std::vector<int>().swap(sub[pid].active);
                continue;
            }
            if (unique_f < 0) {
                // Exact tie: keep hist/thresholds untouched for seeded DFS emit.
                retained += hist_bytes;
                continue;
            }
            const int wn = sub[pid].n;
            const int wdepth = sub[pid].depth;
            const int pbegin = sub[pid].begin;
            const double pimp = sub[pid].impurity;
            const Split split = sub[pid].candidates[unique_f];
            const int nl = split.cut, nr = wn - nl;
            const double gain =
                (double(wn) / n) *
                std::fma(-double(nl) / wn, split.left_gini,
                         std::fma(-double(nr) / wn, split.right_gini, pimp));
            if (gain + eps < min_gain) {
                release_hist(sub[pid].hist, local_pool);
                std::vector<double>().swap(sub[pid].thresholds);
                std::vector<int>().swap(sub[pid].active);
                continue;
            }
            if (wdepth >= bfs_max_depth || sub.size() + 2u > max_sub_nodes ||
                retained + hist_bytes > max_sub_hist_bytes) {
                retained += hist_bytes;
                continue;
            }

            const double thr = sub[pid].thresholds[unique_f];
            const int thr_bin = int(thr);
            sub[pid].threshold = thr;
            std::vector<double>().swap(sub[pid].thresholds);

            std::array<Index, 8> l_total{}, r_total = sub[pid].total;
            const Index *col = sub[pid].hist.data() + std::size_t(unique_f) * bc;
            for (int b = 0; b <= thr_bin; ++b) {
                const Index *hb = col + b * classes;
                for (int c = 0; c < classes; ++c)
                    l_total[c] += hb[c];
            }
            for (int c = 0; c < classes; ++c)
                r_total[c] -= l_total[c];

            const std::int64_t l_sq = sum_squares(l_total, classes);
            const std::int64_t r_sq = sum_squares(r_total, classes);
            const double l_imp = gini(l_sq, nl);
            const double r_imp = gini(r_sq, nr);
            const bool l_term = is_terminal_node(wdepth + 1, nl, l_imp);
            const bool r_term = is_terminal_node(wdepth + 1, nr, r_imp);

            RawVector<Index> parent_hist = std::move(sub[pid].hist);
            child_active.clear();
            if (!l_term || !r_term) {
                for (int f : sub[pid].active) {
                    if (sub[pid].candidates[f].cut >= 0)
                        child_active.push_back(f);
                }
            }
            std::vector<int>().swap(sub[pid].active);

            const int l_idx = int(sub.size());
            const int r_idx = l_idx + 1;
            sub[pid].children = l_idx;

            sub.emplace_back();
            sub.emplace_back();
            {
                PlanNode &l = sub[l_idx];
                l.begin = pbegin;
                l.n = nl;
                l.depth = wdepth + 1;
                l.impurity = l_imp;
                l.squares = l_sq;
                l.is_terminal = l_term;
                l.total = l_total;

                PlanNode &r = sub[r_idx];
                r.begin = pbegin + nl;
                r.n = nr;
                r.depth = wdepth + 1;
                r.impurity = r_imp;
                r.squares = r_sq;
                r.is_terminal = r_term;
                r.total = r_total;
            }

            if (l_term && r_term) {
                release_hist(parent_hist, local_pool);
                continue;
            }

            const int limit = joint ? (thr_bin + 1) * classes - 1 : thr_bin;
            const Index *src_rows = row_ptr[wdepth & 1];
            Index *dst_rows = row_ptr[(wdepth + 1) & 1];
            partition_serial(bytes, d, unique_f, limit, pbegin, wn, nl, wdepth == 0, src_rows,
                             dst_rows);

            const bool left_small = (nl <= nr);
            const int sm_idx = left_small ? l_idx : r_idx;
            const int lg_idx = left_small ? r_idx : l_idx;
            const bool sm_active = left_small ? !l_term : !r_term;
            const bool lg_active = left_small ? !r_term : !l_term;
            const int na = int(child_active.size());

            PlanNode &sm = sub[sm_idx];
            PlanNode &lg = sub[lg_idx];
            Index *sh = nullptr;
            if (sm_active) {
                sm.hist = acquire_hist(local_pool);
                sh = sm.hist.data();
            } else if (cells <= stack_hist_cap) {
                sh = stack_buf;
            } else {
                if (heap_buf.size() != cells)
                    heap_buf.resize(cells);
                sh = heap_buf.data();
            }
            cpu_hist_node(sm.begin, sm.n, dst_rows, child_active.data(), na, sh);

            if (lg_active) {
                lg.hist = std::move(parent_hist);
                sub_hist_active(lg.hist.data(), sh, d, bc, child_active.data(), na);
                lg.active = child_active;
                lg.candidates.resize(d);
                lg.thresholds.resize(d);
                score_range(lg.hist.data(), lg.total, lg.squares, lg.n, child_active.data(), 0, na,
                            lg.candidates, lg.thresholds);
            } else {
                release_hist(parent_hist, local_pool);
            }
            if (sm_active) {
                sm.active = child_active;
                sm.candidates.resize(d);
                sm.thresholds.resize(d);
                score_range(sh, sm.total, sm.squares, sm.n, child_active.data(), 0, na,
                            sm.candidates, sm.thresholds);
            }
            // Push large child first so the smaller child finishes and recycles its histogram
            // immediately, bounding live histograms per worker to O(log(subtree_n)).
            if (lg_active)
                local_stack.push_back(lg_idx);
            if (sm_active)
                local_stack.push_back(sm_idx);
        }
    }

    void build_bfs_waves(std::deque<PlanNode> &plan, std::vector<std::vector<PlanNode>> &subtrees) {
        const std::size_t node_meta_bytes =
            sizeof(PlanNode) + std::size_t(d) * (sizeof(Split) + sizeof(int));
        const std::size_t max_plan_nodes =
            std::max<std::size_t>(1u, bfs_plan_budget / node_meta_bytes);
        const std::size_t hist_bytes = cells * sizeof(Index);
        if (max_plan_nodes < 3u)
            return;

        std::vector<int> wave{0}, next_wave;
        std::vector<SplitJob> split_jobs;
        std::vector<int> gpu_indices, cpu_indices;
        std::vector<int> child_active;
        child_active.reserve(d);
        std::size_t retained_hist_bytes = 0;

        for (int wdepth = 0; !wave.empty() && wdepth < bfs_max_depth; ++wdepth) {
            // Once the frontier is wide enough to saturate all CPU cores and no node is
            // GPU-eligible, finish all disjoint subtrees in a single parallel_for to avoid
            // per-level dispatch barriers and keep recycled histograms inside L1D cache.
            if (wdepth > 0 && workers > 1 && wave.size() >= std::size_t(workers) * 2u &&
                plan.size() + wave.size() * 2u <= max_plan_nodes) {
                int max_wn = 0;
                std::size_t total_rows = 0;
                for (int pid : wave) {
                    const int wn = plan[pid].n;
                    if (wn > max_wn)
                        max_wn = wn;
                    total_rows += std::size_t(wn);
                }
                if (std::size_t(max_wn / 2) * std::size_t(d) < gpu_child_min_entries) {
                    ensure_row_buffers();
                    std::sort(wave.begin(), wave.end(),
                              [&](int a, int b) { return plan[a].n > plan[b].n; });
                    const std::size_t n_sub = wave.size();
                    subtrees.resize(n_sub);
                    const int rem_depth = std::min(8, std::max(1, depth_limit - wdepth));
                    const std::size_t per_sub_cap = std::max<std::size_t>(
                        3u, (max_plan_nodes - plan.size()) / n_sub);
                    const std::size_t rem_hist =
                        bfs_hist_budget > retained_hist_bytes
                            ? (bfs_hist_budget - retained_hist_bytes)
                            : 0u;
                    const std::size_t per_sub_hist =
                        std::max<std::size_t>(hist_bytes, rem_hist / n_sub);
                    const std::size_t est_reserve =
                        std::min<std::size_t>(per_sub_cap, std::size_t(1) << rem_depth);
                    for (std::size_t si = 0; si < n_sub; ++si) {
                        const int pid = wave[si];
                        subtrees[si].reserve(std::min<std::size_t>(est_reserve, 128u));
                        subtrees[si].push_back(std::move(plan[pid]));
                        subtrees[si][0].sub_idx = -1;
                        plan[pid].sub_idx = int(si);
                    }
                    const double est =
                        double(total_rows) * double(d) * 3.0 * double(rem_depth);
                    parallel_for(n_sub, workers, est, [&](std::size_t si) {
                        expand_subtree_local(subtrees[si], per_sub_cap, per_sub_hist);
                    });
                    return;
                }
            }

            split_jobs.clear();
            gpu_indices.clear();
            cpu_indices.clear();
            next_wave.clear();
            std::size_t next_hist_bytes = 0;
            std::size_t gpu_entries = 0;
            int max_parent_rows = 0;

            for (int pid : wave) {
                PlanNode &p = plan[pid];
                auto [unique_f, any_valid] = find_unique_best(p.candidates, p.active);
                if (!any_valid) {
                    release_hist(p.hist, free_hists);
                    std::vector<double>().swap(p.thresholds);
                    std::vector<int>().swap(p.active);
                    continue;
                }
                if (unique_f < 0) {
                    retained_hist_bytes += hist_bytes;
                    continue;
                }
                const Split split = p.candidates[unique_f];
                const int nl = split.cut, nr = p.n - nl;
                const double gain =
                    (double(p.n) / n) *
                    std::fma(-double(nl) / p.n, split.left_gini,
                             std::fma(-double(nr) / p.n, split.right_gini, p.impurity));
                if (gain + eps < min_gain) {
                    release_hist(p.hist, free_hists);
                    std::vector<double>().swap(p.thresholds);
                    std::vector<int>().swap(p.active);
                    continue;
                }
                if (plan.size() + 2u > max_plan_nodes ||
                    retained_hist_bytes + next_hist_bytes + 2u * hist_bytes > bfs_hist_budget) {
                    retained_hist_bytes += hist_bytes;
                    continue;
                }

                const double thr = p.thresholds[unique_f];
                const int thr_bin = int(thr);
                p.threshold = thr;
                std::vector<double>().swap(p.thresholds);

                std::array<Index, 8> l_total{}, r_total = p.total;
                const Index *col = p.hist.data() + std::size_t(unique_f) * bc;
                for (int b = 0; b <= thr_bin; ++b) {
                    const Index *hb = col + b * classes;
                    for (int c = 0; c < classes; ++c)
                        l_total[c] += hb[c];
                }
                for (int c = 0; c < classes; ++c)
                    r_total[c] -= l_total[c];

                const std::int64_t l_sq = sum_squares(l_total, classes);
                const std::int64_t r_sq = sum_squares(r_total, classes);
                const double l_imp = gini(l_sq, nl);
                const double r_imp = gini(r_sq, nr);
                const bool l_term = is_terminal_node(wdepth + 1, nl, l_imp);
                const bool r_term = is_terminal_node(wdepth + 1, nr, r_imp);

                const int l_idx = int(plan.size());
                const int r_idx = l_idx + 1;
                p.children = l_idx;

                plan.emplace_back();
                PlanNode &l = plan.back();
                l.begin = p.begin;
                l.n = nl;
                l.depth = wdepth + 1;
                l.impurity = l_imp;
                l.squares = l_sq;
                l.is_terminal = l_term;
                l.total = l_total;

                plan.emplace_back();
                PlanNode &r = plan.back();
                r.begin = p.begin + nl;
                r.n = nr;
                r.depth = wdepth + 1;
                r.impurity = r_imp;
                r.squares = r_sq;
                r.is_terminal = r_term;
                r.total = r_total;

                if (!l_term || !r_term) {
                    if (p.n > max_parent_rows)
                        max_parent_rows = p.n;
                    child_active.clear();
                    for (int f : p.active) {
                        if (p.candidates[f].cut >= 0)
                            child_active.push_back(f);
                    }
                    std::vector<int>().swap(p.active);
                    if (!l_term && !r_term) {
                        l.active = child_active;
                        r.active = child_active;
                    } else if (!l_term) {
                        l.active = child_active;
                    } else {
                        r.active = child_active;
                    }
                    if (!l_term) {
                        l.candidates.resize(d);
                        l.thresholds.resize(d);
                        next_wave.push_back(l_idx);
                        next_hist_bytes += hist_bytes;
                    }
                    if (!r_term) {
                        r.candidates.resize(d);
                        r.thresholds.resize(d);
                        next_wave.push_back(r_idx);
                        next_hist_bytes += hist_bytes;
                    }
                    const bool left_small = (nl <= nr);
                    const int small_idx = left_small ? l_idx : r_idx;
                    const int large_idx = left_small ? r_idx : l_idx;
                    const bool small_active = left_small ? !l_term : !r_term;
                    const bool large_active = left_small ? !r_term : !l_term;
                    if (small_active)
                        plan[small_idx].hist = acquire_hist(free_hists);
                    const int limit = joint ? (thr_bin + 1) * classes - 1 : thr_bin;
                    const int job_idx = int(split_jobs.size());
                    split_jobs.push_back(
                        {pid, small_idx, large_idx, unique_f, nl, limit, small_active, large_active});
                    const std::size_t sm_entries =
                        std::size_t(left_small ? nl : nr) * std::size_t(d);
                    if (sm_entries >= gpu_child_min_entries) {
                        gpu_indices.push_back(job_idx);
                        gpu_entries += sm_entries;
                    } else {
                        cpu_indices.push_back(job_idx);
                    }
                } else {
                    release_hist(p.hist, free_hists);
                    std::vector<int>().swap(p.active);
                }
            }

            if (split_jobs.empty())
                break;

            ensure_row_buffers();

            if (gpu_entries < gpu_wave_min_entries) {
                cpu_indices.insert(cpu_indices.end(), gpu_indices.begin(), gpu_indices.end());
                gpu_indices.clear();
            }

            const bool fuse_cpu_part =
                gpu_indices.empty() &&
                (cpu_indices.size() >= std::size_t(workers) ||
                 max_parent_rows < part_chunk_min_rows || workers <= 1);
            if (!fuse_cpu_part)
                partition_wave(plan, split_jobs, wdepth);

            id<MTLBuffer> child_ids_buf = ids[(wdepth + 1) & 1];

            @autoreleasepool {
                if (!gpu_indices.empty()) {
                    const std::size_t max_bytes =
                        std::min<std::size_t>(gpu.device.maxBufferLength, max_batch_bytes);
                    const std::size_t max_per_batch =
                        std::max<std::size_t>(1u, max_bytes / hist_bytes);
                    const std::size_t first_end = std::min(gpu_indices.size(), max_per_batch);
                    id<MTLCommandBuffer> cmd = submit_batch(plan, split_jobs, gpu_indices, 0,
                                                            first_end, child_ids_buf);
                    // Overlap CPU small-child histograms with the batched GPU command buffer.
                    run_cpu_jobs(plan, split_jobs, cpu_indices, wdepth, false);
                    wait_cmd(cmd, "Metal batch histogram command failed");
                    finish_gpu_batch(plan, split_jobs, gpu_indices, 0, first_end);

                    for (std::size_t beg = first_end; beg < gpu_indices.size();
                         beg += max_per_batch) {
                        const std::size_t end = std::min(gpu_indices.size(), beg + max_per_batch);
                        id<MTLCommandBuffer> sub_cmd =
                            submit_batch(plan, split_jobs, gpu_indices, beg, end, child_ids_buf);
                        wait_cmd(sub_cmd, "Metal batch histogram command failed");
                        finish_gpu_batch(plan, split_jobs, gpu_indices, beg, end);
                    }
                } else {
                    run_cpu_jobs(plan, split_jobs, cpu_indices, wdepth, fuse_cpu_part);
                }
            }

            for (const auto &job : split_jobs) {
                if (!job.large_active)
                    release_hist(plan[job.parent_idx].hist, free_hists);
            }
            wave.swap(next_wave);
        }
    }

    void split_node_dfs(int begin, int wn, int wdepth, int known, int f, int nl, double thr,
                        const std::array<Index, 8> &total, RawVector<Index> &parent_hist, Work &l,
                        Work &r) {
        const int nr = wn - nl;
        const int thr_bin = int(thr);
        l.begin = begin;
        l.n = nl;
        l.depth = wdepth + 1;
        l.total.fill(0);
        r.begin = begin + nl;
        r.n = nr;
        r.depth = wdepth + 1;
        r.total = total;

        const Index *col = parent_hist.data() + std::size_t(f) * bc;
        for (int b = 0; b <= thr_bin; ++b) {
            const Index *hb = col + b * classes;
            for (int c = 0; c < classes; ++c)
                l.total[c] += hb[c];
        }
        for (int c = 0; c < classes; ++c)
            r.total[c] -= l.total[c];

        l.squares = sum_squares(l.total, classes);
        r.squares = sum_squares(r.total, classes);
        l.impurity = gini(l.squares, nl);
        r.impurity = gini(r.squares, nr);
        l.is_terminal = is_terminal_node(wdepth + 1, nl, l.impurity);
        r.is_terminal = is_terminal_node(wdepth + 1, nr, r.impurity);

        if (l.is_terminal && r.is_terminal) {
            release_hist(parent_hist, free_hists);
            return;
        }

        ensure_row_buffers();
        const int limit = joint ? (thr_bin + 1) * classes - 1 : thr_bin;
        partition_single_parallel(begin, wn, f, nl, limit, wdepth == 0, row_ptr[wdepth & 1],
                                  row_ptr[(wdepth + 1) & 1]);

        const bool left_small = (nl <= nr);
        Work &sm = left_small ? l : r;
        Work &lg = left_small ? r : l;
        const bool sm_active = !sm.is_terminal;
        const bool lg_active = !lg.is_terminal;
        const int *act = order.data() + known;
        const int na = d - known;
        id<MTLBuffer> child_buf = ids[(wdepth + 1) & 1];
        const Index *child_rows = row_ptr[(wdepth + 1) & 1];

        if (std::size_t(sm.n) * std::size_t(d) >= gpu_dfs_min_entries) {
            @autoreleasepool {
                const Index *gh = gpu_hist_single(sm.begin, sm.n, child_buf);
                if (sm_active) {
                    sm.hist = acquire_hist(free_hists);
                    if (na == d) {
                        std::memcpy(sm.hist.data(), gh, cells * sizeof(Index));
                    } else {
                        for (int a = 0; a < na; ++a) {
                            const std::size_t off = std::size_t(act[a]) * bc;
                            std::memcpy(sm.hist.data() + off, gh + off, bc * sizeof(Index));
                        }
                    }
                }
                if (lg_active) {
                    lg.hist = std::move(parent_hist);
                    sub_hist_active(lg.hist.data(), gh, d, bc, act, na);
                } else {
                    release_hist(parent_hist, free_hists);
                }
            }
        } else {
            alignas(64) Index stack_buf[stack_hist_cap];
            RawVector<Index> heap_buf;
            Index *sh = nullptr;
            if (sm_active) {
                sm.hist = acquire_hist(free_hists);
                sh = sm.hist.data();
            } else if (cells <= stack_hist_cap) {
                sh = stack_buf;
            } else {
                heap_buf.resize(cells);
                sh = heap_buf.data();
            }
            cpu_hist_node(sm.begin, sm.n, child_rows, act, na, sh);
            if (lg_active) {
                lg.hist = std::move(parent_hist);
                sub_hist_active(lg.hist.data(), sh, d, bc, act, na);
            } else {
                release_hist(parent_hist, free_hists);
            }
        }
    }

    void emit_preorder_dfs(std::deque<PlanNode> &plan,
                           std::vector<std::vector<PlanNode>> &subtrees) {
        std::vector<DfsFrame> stack;
        stack.reserve(std::min<std::size_t>(std::size_t(depth_limit) + 4u, 256u));
        stack.push_back({-1, 0, -1, false, 0, {}});

        while (!stack.empty()) {
            DfsFrame frame = std::move(stack.back());
            stack.pop_back();

            if (frame.tree_idx >= -1) {
                int owner = frame.tree_idx;
                int nidx = frame.node_idx;
                if (owner == -1 && plan[nidx].sub_idx >= 0) {
                    owner = plan[nidx].sub_idx;
                    nidx = 0;
                }
                PlanNode &pn = (owner == -1) ? plan[nidx] : subtrees[owner][nidx];
                const int id =
                    append_node(pn.n, pn.depth, frame.parent, frame.left, pn.impurity, pn.total);
                if (pn.is_terminal)
                    continue;
                int known = frame.known;
                const int f = select_feature(pn.candidates, known, order, constants, seed);
                if (f < 0) {
                    release_hist(pn.hist, free_hists);
                    continue;
                }
                if (pn.children >= 0) {
                    // Unique winning feature expanded during BFS/subtree phase;
                    // select_feature above still advanced seed, order, constants, and known.
                    nodes[id].feature = f;
                    nodes[id].threshold = pn.threshold;
                    stack.push_back({owner, pn.children + 1, id, false, known, {}});
                    stack.push_back({owner, pn.children, id, true, known, {}});
                    continue;
                }
                const Split split = pn.candidates[f];
                const int nl = split.cut, nr = pn.n - nl;
                const double gain =
                    (double(pn.n) / n) *
                    std::fma(-double(nl) / pn.n, split.left_gini,
                             std::fma(-double(nr) / pn.n, split.right_gini, pn.impurity));
                if (gain + eps < min_gain) {
                    release_hist(pn.hist, free_hists);
                    continue;
                }
                const double thr = pn.thresholds[f];
                nodes[id].feature = f;
                nodes[id].threshold = thr;
                Work l, r;
                split_node_dfs(pn.begin, pn.n, pn.depth, known, f, nl, thr, pn.total, pn.hist, l,
                               r);
                stack.push_back({-2, -1, id, false, known, std::move(r)});
                stack.push_back({-2, -1, id, true, known, std::move(l)});
                continue;
            }

            Work w = std::move(frame.work);
            const int id =
                append_node(w.n, w.depth, frame.parent, frame.left, w.impurity, w.total);
            if (w.is_terminal) {
                release_hist(w.hist, free_hists);
                continue;
            }
            const int na = d - frame.known;
            const int *act = order.data() + frame.known;
            const double score_est = double(na) * double(bc) * 3.0;
            if (na >= 4 && score_est >= mlx_radius::SERIAL_NS) {
                const int chunks = std::min(na, workers);
                parallel_for(chunks, workers, score_est, [&](std::size_t ch) {
                    const int ab = int(ch * std::size_t(na) / std::size_t(chunks));
                    const int ae = int((ch + 1u) * std::size_t(na) / std::size_t(chunks));
                    score_range(w.hist.data(), w.total, w.squares, w.n, act, ab, ae,
                                dfs_candidates, dfs_thresholds);
                });
            } else {
                score_range(w.hist.data(), w.total, w.squares, w.n, act, 0, na, dfs_candidates,
                            dfs_thresholds);
            }
            int known = frame.known;
            const int f = select_feature(dfs_candidates, known, order, constants, seed);
            if (f < 0) {
                release_hist(w.hist, free_hists);
                continue;
            }
            const Split split = dfs_candidates[f];
            const int nl = split.cut, nr = w.n - nl;
            const double gain =
                (double(w.n) / n) *
                std::fma(-double(nl) / w.n, split.left_gini,
                         std::fma(-double(nr) / w.n, split.right_gini, w.impurity));
            if (gain + eps < min_gain) {
                release_hist(w.hist, free_hists);
                continue;
            }
            const double thr = dfs_thresholds[f];
            nodes[id].feature = f;
            nodes[id].threshold = thr;
            Work l, r;
            split_node_dfs(w.begin, w.n, w.depth, known, f, nl, thr, w.total, w.hist, l, r);
            stack.push_back({-2, -1, id, false, known, std::move(r)});
            stack.push_back({-2, -1, id, true, known, std::move(l)});
        }
    }

    HistDevice &gpu;
    int n, d, classes, depth_limit, min_split, min_leaf, bins;
    std::size_t bc;
    bool joint;
    unsigned seed;
    double min_gain;
    std::size_t cells;
    TileConfig tcfg;
    int workers;
    const Index *y;
    std::vector<int> order, constants;
    std::vector<Split> dfs_candidates;
    std::vector<double> dfs_thresholds;
    std::vector<RawVector<Index>> free_hists;
    std::vector<BatchTile> host_tiles;
    RawVector<unsigned char> flags;
    id<MTLBuffer> xbuf, coords, ybuf, sums, invalid, batch_tiles_buf;
    id<MTLBuffer> ids[2];
    NSUInteger x_offset = 0, y_offset = 0;
    Index *row_ptr[2] = {nullptr, nullptr};
    const unsigned char *bytes = nullptr;
};
} // namespace

PyObject *mlx_tree_hist_ready(PyObject *, PyObject *) {
    return PyBool_FromLong(hist_is_ready.load(std::memory_order_acquire));
}

PyObject *mlx_tree_hist_prepare(PyObject *, PyObject *) {
    if (!check_hist_process())
        return nullptr;
    try {
        if (hist_device_ptr.load(std::memory_order_acquire))
            Py_RETURN_TRUE;
        const auto &startup = prepare_hist_device();
        if (startup.wait_for(std::chrono::seconds(0)) == std::future_status::ready &&
            !startup.get())
            Py_RETURN_FALSE;
        Py_RETURN_TRUE;
    } catch (...) {
        return raise_exception(std::current_exception());
    }
}

PyObject *mlx_tree_hist_fit(PyObject *, PyObject *args) {
    PyObject *x_obj, *y_obj;
    int c, depth, split, leaf, bins;
    unsigned seed;
    double gain;
    if (!PyArg_ParseTuple(args, "OOiiiiIdi", &x_obj, &y_obj, &c, &depth, &split, &leaf, &seed,
                          &gain, &bins))
        return nullptr;
    Buffer x, y;
    if (!get_buffer(x_obj, x, false, "X", DType::f32, 2) ||
        !get_buffer(y_obj, y, false, "y", DType::i32, 1))
        return nullptr;
    if (x.dim(0) < 1 || x.dim(0) > INT_MAX || x.dim(1) < 1 || x.dim(1) > INT_MAX || c < 1 ||
        c > 8 || y.dim(0) != x.dim(0) || depth < 0 || split < 2 || leaf < 1 || bins < 2 ||
        bins > 256 || !(gain >= 0.) || std::size_t(x.dim(1)) * bins * c > UINT_MAX) {
        PyErr_SetString(PyExc_ValueError, "invalid histogram tree dimensions");
        return nullptr;
    }
    if (!check_hist_process())
        return nullptr;
    std::unique_ptr<HistogramBuilder> tree;
    bool supported = false;
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS @autoreleasepool {
        try {
            if (auto *gpu = get_hist_device()) {
                tree = std::make_unique<HistogramBuilder>(
                    *gpu, x.data<const float>(), y.data<const Index>(), int(x.dim(0)),
                    int(x.dim(1)), c, depth, split, leaf, seed, gain, bins);
                supported = tree->build();
            }
        } catch (...) {
            error = std::current_exception();
        }
    }
    Py_END_ALLOW_THREADS if (error) return raise_exception(error);
    if (!supported)
        Py_RETURN_NONE;
    return Py_BuildValue("y#y#i", reinterpret_cast<const char *>(tree->nodes.data()),
                         Py_ssize_t(tree->nodes.size() * sizeof(Node)),
                         reinterpret_cast<const char *>(tree->counts.data()),
                         Py_ssize_t(tree->counts.size() * sizeof(Index)), tree->depth);
}
