// Hybrid exact CART. Metal marks competitive blocks using a conservative score
// bound, then the shared CPU builder certifies splits and advances seeded DFS.
#include "_tree_builder.h"
#include "_tree_fit_shaders.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <future>
#include <unistd.h>

#ifdef MLX_TREE_EMBEDDED_LIBRARY
#include "_tree_metallib.h"
#endif

PyObject* mlx_tree_hist_fit(PyObject*, PyObject*);

// Both splitters share device discovery. Loading this extension alone does
// not touch Metal. A missing GPU is the only setup failure eligible for CPU fallback.
id<MTLDevice> mlx_tree_metal_device() {
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device;
}

id<MTLLibrary> mlx_tree_library(id<MTLDevice> device, const char* source) {
#ifdef MLX_TREE_EMBEDDED_LIBRARY
    // Wheels built with the Metal toolchain carry platform-portable AIR.
    // Source-only builds, and drivers unable to decode that AIR, use MSL.
    static id<MTLLibrary> embedded = [device newLibraryWithData:
        dispatch_data_create(tree_metallib, sizeof(tree_metallib)-1, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT)
        error:nullptr];
    if (embedded) return embedded;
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
constexpr unsigned lanes = 128, tile = 512, max_classes = 16;

struct NoDevice {};

struct FitPipelines {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> child, prefix, score;

    id<MTLComputePipelineState> pipeline(NSString* name) {
        NSError* error = nil;
        auto fn = [library newFunctionWithName:name];
        if (!fn) throw std::runtime_error("Metal tree kernel absent from library");
        auto state = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!state) throw std::runtime_error(error.localizedDescription.UTF8String ?: "Metal tree pipeline unavailable");
        if (state.threadExecutionWidth != 32) throw std::runtime_error("unsupported Metal SIMD group width");
        return state;
    }

    explicit FitPipelines(id<MTLDevice> gpu) : device(gpu) {
        queue = [device newCommandQueue];
        if (!queue) throw std::runtime_error("Metal tree command queue unavailable");
        library = mlx_tree_library(device, tree_fit_msl);
        child = pipeline(@"class_histogram");
        prefix = pipeline(@"prefix_counts");
        score = pipeline(@"score_tiles");
    }

    // Function-local statics initialize once under concurrent fits. Only the
    // frontier specialization (or fallback partition) actually dispatched is built.
    id<MTLComputePipelineState> frontier(int classes) {
        if (classes == 2) {
            static id<MTLComputePipelineState> binary = pipeline(@"frontier_binary");
            return binary;
        }
        if (classes <= 4) {
            static id<MTLComputePipelineState> four = pipeline(@"frontier_four");
            return four;
        }
        static id<MTLComputePipelineState> many = pipeline(@"frontier_other");
        return many;
    }

    struct Partition { id<MTLComputePipelineState> count, prefix, scatter; };
    const Partition& partition() {
        static const Partition states{pipeline(@"partition_count"), pipeline(@"partition_prefix"),
                                      pipeline(@"partition_scatter")};
        return states;
    }
};

std::atomic<bool> split_ready{false};
std::atomic<pid_t> split_process{0};

// Record the first generic training process before entering Metal or starting
// its worker. All callers in that process publish the same PID.
bool check_split_process() {
    const pid_t pid = getpid();
    const pid_t owner = split_process.load(std::memory_order_relaxed);
    if (owner == 0) split_process.store(pid, std::memory_order_relaxed);
    else if (owner != pid) {
        PyErr_SetString(PyExc_RuntimeError, "DecisionTreeClassifier inherited Metal training after fork. "
                                            "Use multiprocessing's 'spawn' start method for this operation.");
        return false;
    }
    return true;
}

using RootStartup = std::shared_future<FitPipelines*>;
struct ReleaseStartup {
    void operator()(RootStartup* startup) const {
        // Only the parent can join its worker. A raw-forked child that exits
        // normally must also avoid waiting for the disappeared thread.
        if (getpid() == split_process.load(std::memory_order_relaxed)) delete startup;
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

struct Job {
    std::uint32_t rows, columns, classes, size, base, tiles, histbase, minleaf;
};

class MetalTraining final : public TrainingBackend {
    FitPipelines* ps = nullptr;
    const Index* input_labels;
    const int n, d, k, min_leaf;
    const float* x;
    id<MTLBuffer> labels, banks[2], hist, maxima, features, route;
    std::vector<int> ids;

    id<MTLBuffer> buffer(std::size_t bytes, const void* init = nullptr) {
        if (!bytes || bytes > ps->device.maxBufferLength) throw std::bad_alloc();
        id<MTLBuffer> b = init ? [ps->device newBufferWithBytes:init length:bytes options:MTLResourceStorageModeShared]
            : [ps->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) throw std::bad_alloc();
        return b;
    }
    using PageBuffer = std::unique_ptr<void, decltype(&std::free)>;
    static PageBuffer host_pages(std::size_t bytes) {
        void* ptr = nullptr;
        if (posix_memalign(&ptr, getpagesize(), bytes)) throw std::bad_alloc();
        return PageBuffer(ptr, &std::free);
    }

    id<MTLBuffer> adopt_pages(PageBuffer& pages, std::size_t bytes, bool contains_sorted) {
        if (bytes > ps->device.maxBufferLength) throw std::bad_alloc();
        auto bank = [ps->device newBufferWithBytesNoCopy:pages.get() length:bytes options:MTLResourceStorageModeShared
            deallocator:^(void* ptr, NSUInteger){ std::free(ptr); }];
        if (!bank) return buffer(bytes, contains_sorted ? pages.get() : nullptr);
        pages.release();
        return bank;
    }
    void attach_banks(PageBuffer& first, PageBuffer& second, std::size_t bytes, bool sorted_data) {
        if (!ps) throw NoDevice{};
        banks[0] = adopt_pages(first, bytes, sorted_data);
        banks[1] = adopt_pages(second, bytes, false);
    }

    Job job(const Task& task, int offset) const {
        return {unsigned(n), unsigned(d), unsigned(k), unsigned(task.size),
            unsigned(std::size_t(task.begin)*d), unsigned((std::uint64_t(task.size)+tile-1)/tile),
            unsigned(offset), unsigned(min_leaf)};
    }
    void submit(const Task& task, const Job& j, id<MTLComputeCommandEncoder> enc,
                id<MTLBuffer> bank, int active) {
        [enc setBuffer:bank offset:0 atIndex:0];
        [enc setBuffer:labels offset:0 atIndex:1];
        [enc setBuffer:features offset:0 atIndex:2];
        [enc setBuffer:hist offset:0 atIndex:3];
        [enc setBytes:&j length:sizeof(j) atIndex:4];
        [enc setComputePipelineState:ps->child];
        auto groups = MTLSizeMake(j.tiles,active,1);
        auto threads = MTLSizeMake(lanes,1,1);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:ps->prefix];
        [enc dispatchThreads:MTLSizeMake(k,active,1)
            threadsPerThreadgroup:MTLSizeMake(k,std::max(1,32/k),1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:ps->score];
        [enc setBytes:task.total.data() length:k*sizeof(Index) atIndex:8];
        [enc setBuffer:maxima offset:0 atIndex:9];
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    }
    void wait(id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> enc) {
        if (!cmd || !enc) throw std::runtime_error("Metal tree command encoding failed");
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: "Metal tree kernel failed");
    }
    // The label index and class counts are exact. Convert only these bounded
    // integers to float on the GPU; its nonnegative proxy is sum(Lc²/L+Rc²/R).
    // Since 0 <= proxy <= N, conversion/squaring, up to K FMA additions, two
    // divisions and one addition each contribute at most O(N*float_epsilon).
    // The two-sided margin below covers both the maximizing and competing
    // tiles, including CPU Gini's double cancellation near a tie.
    static double score_cutoff(float maximum, int classes, int size) {
        return maximum - (8. * (classes+4) * std::numeric_limits<float>::epsilon() * size);
    }
    void certify(Task& task, const Job& j, Entry* src, int active) {
        const auto* y = static_cast<const Index*>(labels.contents);
        auto* maxima_data = static_cast<const float*>(maxima.contents) + j.histbase;
        const auto* hist_data = static_cast<const unsigned*>(hist.contents);
        const std::size_t blocks = std::size_t(active)*j.tiles;
        const float maximum = *std::max_element(maxima_data, maxima_data+blocks);
        const double cutoff = score_cutoff(maximum, k, task.size);
        parallel_for(active, std::thread::hardware_concurrency(), double(active)*tile*4.,
            [&](std::size_t pos) {
            int f = ids[pos];
            const Entry* data = src + std::size_t(f)*task.size;
            Split& best = task.candidates[f];
            if (data[task.size-1].value <= data[0].value + feature_tolerance) {
                best.cut = -1;
                return;
            }
            for (unsigned b=0;b<j.tiles;++b) {
                auto slot = pos*j.tiles+b;
                if (!std::isfinite(maxima_data[slot]) || maxima_data[slot] < cutoff) continue;
                const unsigned* prefix = hist_data + (j.histbase+slot)*k;
                std::array<int,max_classes> left{};
                std::int64_t ls=0,rs=0;
                for (int c=0;c<k;++c) {
                    left[c]=int(prefix[c]);
                    const std::int64_t l=left[c],r=task.total[c]-l;
                    ls+=l*l; rs+=r*r;
                }
                int end=int(std::min<std::uint64_t>(std::uint64_t(b+1)*tile, task.size-min_leaf));
                for (int p=int(b*tile)+1;p<=end;++p) {
                    const int c=y[data[p-1].row], count=left[c]++;
                    ls+=2LL*count+1;
                    rs-=2LL*(task.total[c]-count)-1;
                    if (p<min_leaf || data[p].value<=data[p-1].value+feature_tolerance) continue;
                    const double l=gini(ls,p), r=gini(rs,task.size-p);
                    const double s=std::fma(-double(task.size-p),r,-p*l);
                    if (s>best.score) best={s,p,l,r};
                }
            }
        });
    }
public:
    MetalTraining(const float* input, const Index* y, int rows, int dim,
                  int classes, int minleaf)
        : input_labels(y), n(rows), d(dim), k(classes), min_leaf(minleaf), x(input), ids(dim) {
        const auto entries = std::size_t(n)*d;
        if (entries > UINT32_MAX) throw InputError("Metal tree matrix exceeds 32-bit indexing");
        std::iota(ids.begin(),ids.end(),0);
    }
    const Index* label_data() const { return input_labels; }
    bool used_device() const { return ps != nullptr; }
    void prepare_root(Task& root, Entry*& sorted, Entry*& scratch) override {
        @autoreleasepool {
            const auto& startup = prepare_pipelines();
            auto j = job(root, 0);
            const auto workers = std::thread::hardware_concurrency();
            const auto entries = std::size_t(n) * d;
            const auto page = std::size_t(getpagesize());
            const auto bytes = (entries*sizeof(Entry) + page-1) / page * page;
            // Large allocations must respect this device's buffer limit before
            // touching pages. For ordinary cold fits the presort overlaps Metal setup.
            const bool attach_first = bytes > (std::size_t(1) << 28) ||
                startup.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
            if (attach_first) {
                ps = startup.get();
                if (!ps) throw NoDevice{};
                if (bytes > ps->device.maxBufferLength) throw std::bad_alloc();
            }
            auto first = host_pages(bytes), second = host_pages(bytes);
            if (attach_first) attach_banks(first, second, bytes, false);
            sorted = static_cast<Entry*>(attach_first ? banks[0].contents : first.get());
            scratch = static_cast<Entry*>(attach_first ? banks[1].contents : second.get());
            if (d >= 32 && entries >= (std::size_t(1) << 22)) {
                // Gather short row blocks into the first bank while the original
                // rows fit in cache. Each radix worker then scans one contiguous
                // column. Its first pass writes to the other bank.
                constexpr std::size_t block_rows = 512;
                parallel_for((n + block_rows - 1) / block_rows, workers, double(entries)*8.,
                    [&](std::size_t block) {
                    const auto begin = block * block_rows;
                    const auto end = std::min(begin + block_rows, std::size_t(n));
                    for (int f = 0; f < d; ++f) {
                        Entry* column = sorted + std::size_t(f)*n;
                        for (auto row = begin; row < end; ++row)
                            column[row].value = x[row*d+f];
                    }
                });
                parallel_for(d, workers, double(entries)*25., [&](std::size_t f) {
                    auto* column = sorted + f*n;
                    sort_feature_values(n, column, scratch + f*n, [&](int row) { return column[row].value; });
                });
            } else {
                parallel_for(d, workers, double(entries)*25., [&](std::size_t f) {
                    sort_feature(x+f, d, n, sorted+f*n, scratch+f*n);
                });
            }
            // Device discovery and pipeline loading ran concurrently with the
            // radix presort. Metal takes ownership of those same host pages.
            if (!attach_first) {
                ps = startup.get();
                attach_banks(first, second, bytes, true);
                sorted = static_cast<Entry*>(banks[0].contents);
                scratch = static_cast<Entry*>(banks[1].contents);
            }
            labels = buffer(std::size_t(n)*sizeof(Index), input_labels);
            const auto slots = ((std::size_t(n)+tile-1)/tile + 1)*d;
            if (slots*k > UINT32_MAX) throw InputError("Metal tree scratch exceeds 32-bit indexing");
            hist=buffer(slots*k*sizeof(unsigned));
            maxima=buffer(slots*sizeof(float)); features=buffer(std::size_t(d)*sizeof(int),ids.data());
            route=buffer(n);
            auto cmd=[ps->queue commandBuffer]; auto enc=[cmd computeCommandEncoder];
            submit(root,j,enc,banks[0],d);
            wait(cmd,enc);
            certify(root,j,sorted,d);
        }
    }
    // One SIMD group owns a column of a parent and both child columns. The host
    // and GPU work on disjoint parent row ranges in the same two shared banks.
    struct Family {
        uint32_t base, left, right;
        uint32_t total_left[max_classes], total_right[max_classes];
        uint32_t active_left, active_right;
    };
    static_assert(sizeof(Family) == (5 + 2 * max_classes) * sizeof(uint32_t));
    id<MTLBuffer> families, frontier_scores;

    void reserve_buffer(id<MTLBuffer> __strong& storage, std::size_t bytes) {
        if (!storage || storage.length < bytes) storage = buffer(bytes);
    }

    id<MTLCommandBuffer> submit_frontier(const std::deque<PlannedNode>& plan,
                                        const std::vector<int>& parents, int depth) {
        const auto columns = parents.size() * d;
        reserve_buffer(families, parents.size() * sizeof(Family));
        reserve_buffer(frontier_scores, columns * 2 * sizeof(float));
        auto* info = static_cast<Family*>(families.contents);
        for (std::size_t i = 0; i < parents.size(); ++i) {
            const auto first = plan[parents[i]].children;
            const Task& left = plan[first].task;
            const Task& right = plan[first+1].task;
            info[i].base = uint32_t(left.begin) * d;
            info[i].left = left.size;
            info[i].right = right.size;
            info[i].active_left = !left.candidates.empty();
            info[i].active_right = !right.candidates.empty();
            std::copy(left.total.begin(), left.total.end(), info[i].total_left);
            std::copy(right.total.begin(), right.total.end(), info[i].total_right);
        }
        auto cmd = [ps->queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) throw std::runtime_error("Metal tree frontier encoder unavailable");
        [enc setComputePipelineState:ps->frontier(k)];
        [enc setBuffer:banks[depth%2] offset:0 atIndex:0];
        [enc setBuffer:banks[1-depth%2] offset:0 atIndex:1];
        [enc setBuffer:route offset:0 atIndex:2];
        [enc setBuffer:labels offset:0 atIndex:3];
        [enc setBuffer:families offset:0 atIndex:4];
        [enc setBuffer:frontier_scores offset:0 atIndex:5];
        uint32_t config[4] = {unsigned(d), unsigned(k), unsigned(min_leaf), 0};
        [enc setBytes:config length:sizeof(config) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(columns*32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
        [cmd commit];
        return cmd;
    }

    void certify_frontier(std::deque<PlannedNode>& plan, const std::vector<int>& parents, int depth,
                          id<MTLCommandBuffer> cmd) {
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: "Metal tree frontier failed");
        const auto* maxima = static_cast<const float*>(frontier_scores.contents);
        const auto* dst = static_cast<const Entry*>(banks[1-depth%2].contents);
        const auto* y = label_data();
        parallel_for(parents.size()*2, std::thread::hardware_concurrency(), double(parents.size())*d*64.,
            [&](std::size_t job) {
            const auto parent = parents[job/2];
            const auto side = job%2;
            Task& child = plan[plan[parent].children+side].task;
            if (child.candidates.empty()) return;
            const float* scores = maxima + (job/2)*d*2 + side;
            float maximum = -INFINITY;
            for (int f = 0; f < d; ++f) maximum = std::fmax(maximum, scores[2*f]);
            const double cutoff = score_cutoff(maximum, k, child.size);
            for (int f = 0; f < d; ++f) {
                const float score = scores[2*f];
                if (std::isnan(score)) {
                    child.candidates[f].cut = -1;  // Sentinel from a constant column.
                } else if (std::isfinite(score) && score >= cutoff) {
                    const Entry* column = dst + std::size_t(child.begin)*d + std::size_t(f)*child.size;
                    child.candidates[f] = best_threshold(column, child.size, y, k, child.total.data(),
                                                         child.squares, min_leaf);
                }
            }
        });
    }

    void partition_frontier_host(std::deque<PlannedNode>& plan, const std::vector<int>& parents,
                                 int depth, const unsigned char* goes_left) {
        const auto* src = static_cast<const Entry*>(banks[depth%2].contents);
        auto* dst = static_cast<Entry*>(banks[1-depth%2].contents);
        const Index* y = label_data();
        parallel_for(parents.size()*d, std::thread::hardware_concurrency(), double(n)*d,
            [&](std::size_t index) {
            const auto& parent = plan[parents[index/d]];
            auto& left = plan[parent.children].task;
            auto& right = plan[parent.children+1].task;
            int f = int(index%d);
            const Entry* in = src + std::size_t(parent.task.begin)*d + std::size_t(f)*parent.task.size;
            Entry* lo = dst + std::size_t(left.begin)*d + std::size_t(f)*left.size;
            Entry* hi = dst + std::size_t(right.begin)*d + std::size_t(f)*right.size;
            int lp = 0, rp = 0;
            for (int i = 0; i < parent.task.size; ++i) {
                const Entry e = in[i];
                if (goes_left[e.row]) lo[lp++] = e; else hi[rp++] = e;
            }
            auto score = [&](Task& child, const Entry* column) {
                if (child.candidates.empty()) return;
                auto& best = child.candidates[f];
                if (column[child.size-1].value <= column[0].value + feature_tolerance) best.cut = -1;
                else if (k == 2)
                    best = binary_best_threshold(column, child.size, y, child.total.data(), min_leaf);
                else best = best_threshold(column, child.size, y, k, child.total.data(), child.squares, min_leaf);
            };
            score(left, lo);
            score(right, hi);
        });
    }

    // Scoring a feature is independent of the seed. The winning feature is
    // independent too when the maximum is unique. At a tie, retain that node's
    // sorted ranges and let the original depth-first feature draw decide.
    static int unique_best(const std::vector<Split>& candidates) {
        double best = -INFINITY;
        int feature = -1;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const double score = candidates[i].score;
            if (score > best) { best = score; feature = int(i); }
            else if (score == best) feature = -1;
        }
        return feature;
    }

    void plan_descendants(Task& root, std::deque<PlannedNode>& plan, int max_depth,
                          int min_split, double min_gain) override {
        if (std::size_t(n)*d < 65536) return;
        // Cap retained candidates for very wide or severely unbalanced trees.
        // The standard depth-first builder finishes every unexpanded subtree.
        constexpr std::size_t budget = 96 * 1024 * 1024;
        const auto max_nodes = budget / (sizeof(PlannedNode) + d*sizeof(Split) + k*sizeof(Index));
        if (max_nodes < 3) return;
        root.plan_index = 0;
        plan.push_back({root});
        std::vector<int> wave{0}, next, on_host, on_gpu;
        auto* goes_left = static_cast<unsigned char*>(route.contents);
        const auto* y = label_data();
        for (int depth = 0; !wave.empty() && depth < 48; ++depth) {
            @autoreleasepool {
                const auto* src = static_cast<const Entry*>(banks[depth%2].contents);
                std::size_t gpu_entries = 0;
                on_host.clear(); on_gpu.clear(); next.clear();
                for (int id : wave) {
                    auto& parent = plan[id];
                    const auto& t = parent.task;
                    if (t.size < 8 || plan.size() + 2 > max_nodes) continue;
                    const int f = unique_best(t.candidates);
                    if (f < 0) continue;
                    const Split split = t.candidates[f];
                    if (split_gain(t, split, n) + eps < min_gain) continue;
                    const int cut = split.cut;
                    const Entry* column = src + std::size_t(t.begin)*d + std::size_t(f)*t.size;
                    parent.threshold = (double(column[cut-1].value) + double(column[cut].value))*.5;
                    Task left{t.begin, cut, depth+1, 0, -1, true, std::vector<Index>(k)};
                    Task right{t.begin+cut, t.size-cut, depth+1, 0, -1, false, t.total};
                    route_children(column, y, goes_left, left, right, d, max_depth, min_split, min_leaf);
                    parent.children = int(plan.size());
                    left.plan_index = parent.children;
                    right.plan_index = parent.children+1;
                    if (!left.candidates.empty()) next.push_back(left.plan_index);
                    if (!right.candidates.empty()) next.push_back(right.plan_index);
                    if (!left.candidates.empty() || !right.candidates.empty()) {
                        if (t.size <= 2048) { on_gpu.push_back(id); gpu_entries += std::size_t(t.size)*d; }
                        else on_host.push_back(id);
                    }
                    plan.push_back({std::move(left)});
                    plan.push_back({std::move(right)});
                }
                // A SIMD group walks one parent column. Larger parents have
                // too little GPU parallelism, and small batches cannot amortize dispatch.
                if (on_gpu.size()*d < 512 || gpu_entries < 1000000) {
                    on_host.insert(on_host.end(), on_gpu.begin(), on_gpu.end());
                    on_gpu.clear();
                }
                auto cmd = on_gpu.empty() ? nil : submit_frontier(plan, on_gpu, depth);
                partition_frontier_host(plan, on_host, depth, goes_left);
                if (cmd) certify_frontier(plan, on_gpu, depth, cmd);
                wave.swap(next);
            }
        }
    }

    bool handles_children(int size, int active) const override {
        return size >= 4096 && std::size_t(size)*active >= 2500000;
    }
    void partition_and_score(Task& l, Task& r, Entry* target, int known,
                          const std::vector<int>& order, const unsigned char* goes_left) override {
        @autoreleasepool {
            const int active=d-known;
            std::copy(order.begin()+known,order.end(),ids.begin());
            std::memcpy(features.contents,ids.data(),std::size_t(active)*sizeof(int));
            auto jl=job(l,0), jr=job(r,jl.tiles*active);
            auto bank=banks[l.depth%2];
            auto cmd=[ps->queue commandBuffer]; auto enc=[cmd computeCommandEncoder];
            std::memcpy(route.contents,goes_left,n);
            struct { unsigned columns, size, base, tiles, left; } part = {
                unsigned(d), unsigned(l.size+r.size), jl.base,
                unsigned((std::uint64_t(l.size+r.size)+tile-1)/tile), unsigned(l.size)};
            [enc setBuffer:banks[1-l.depth%2] offset:0 atIndex:0];
            [enc setBuffer:route offset:0 atIndex:1];
            [enc setBuffer:features offset:0 atIndex:2];
            [enc setBuffer:hist offset:0 atIndex:3];
            [enc setBytes:&part length:sizeof(part) atIndex:4];
            [enc setBuffer:bank offset:0 atIndex:5];
            [enc setComputePipelineState:ps->partition().count];
            auto groups = MTLSizeMake(part.tiles,active,1);
            auto threads = MTLSizeMake(lanes,1,1);
            [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:ps->partition().prefix];
            [enc dispatchThreads:MTLSizeMake(active,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:ps->partition().scatter];
            [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (!l.candidates.empty()) submit(l,jl,enc,bank,active);
            if (!r.candidates.empty()) submit(r,jr,enc,bank,active);
            wait(cmd,enc);
            if (!l.candidates.empty()) certify(l,jl,target,active);
            if (!r.candidates.empty()) certify(r,jr,target+std::size_t(d)*l.size,active);
        }
    }
};

PyObject* fit(PyObject*, PyObject* args) {
    PyObject *xobj,*yobj;
    int k,depth,minsplit,minleaf; unsigned seed; double gain;
    if (!PyArg_ParseTuple(args,"OOiiiiId",&xobj,&yobj,&k,&depth,&minsplit,&minleaf,&seed,&gain)) return nullptr;
    Buffer x,y;
    if (!get_buffer(xobj,x,false,"X",DType::f32,2) ||
        !get_buffer(yobj,y,false,"y",DType::i32,1)) return nullptr;
    if (x.dim(0)<=0 || x.dim(1)<=0 || x.dim(0)>INT_MAX || x.dim(1)>INT_MAX ||
        x.dim(0)!=y.dim(0) || k<1 || k>x.dim(0) || k>int(max_classes) ||
        depth<0 || minsplit<2 || minleaf<1 || !(gain>=0)) {
        PyErr_SetString(PyExc_ValueError,"invalid Metal tree dimensions or split controls");
        return nullptr;
    }
    if (!check_split_process()) return nullptr;
    std::unique_ptr<Builder> model;
    std::exception_ptr error;
    bool absent = false;
    Py_BEGIN_ALLOW_THREADS
    @autoreleasepool {
        try {
            MetalTraining backend(x.data<const float>(),y.data<const Index>(),int(x.dim(0)),int(x.dim(1)),k,minleaf);
            model=std::make_unique<Builder>(x.data<const float>(),backend.label_data(),
                int(x.dim(0)),int(x.dim(1)),k,depth,minsplit,minleaf,seed,gain,&backend);
            model->run();
            if (!backend.used_device() && !mlx_tree_metal_device()) absent = true;
        } catch (const NoDevice&) { absent = true; } catch (...) { error=std::current_exception(); }
    }
    Py_END_ALLOW_THREADS
    if (error) return raise_exception(error);
    if (absent) Py_RETURN_NONE;
    return Py_BuildValue("y#y#i", reinterpret_cast<const char*>(model->nodes.data()),
        Py_ssize_t(model->nodes.size()*sizeof(Node)), reinterpret_cast<const char*>(model->counts.data()),
        Py_ssize_t(model->counts.size()*sizeof(Index)),model->depth);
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
    }
    catch (...) { return raise_exception(std::current_exception()); }
}

PyMethodDef methods[] = {
    {"available", available, METH_NOARGS, "Check for a Metal device without compiling pipelines."},
    {"split_ready", ready, METH_NOARGS, "Check generic root readiness without starting Metal."},
    {"prepare_split", prepare_split, METH_NOARGS, "Prepare the generic Metal root asynchronously. Return False once device absence is known."},
    {"fit",fit,METH_VARARGS,"Build a tree with Metal split screening and double-precision certification."},
    {"fit_hist",mlx_tree_hist_fit,METH_VARARGS,"Build a tree on exact integer histograms."},
    {nullptr,nullptr,0,nullptr}
};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_tree_fit_metal",nullptr,-1,methods};
}  // namespace

PyMODINIT_FUNC PyInit__tree_fit_metal() { return PyModule_Create(&module); }
