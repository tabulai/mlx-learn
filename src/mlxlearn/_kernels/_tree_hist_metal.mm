// Exact CART histograms for small nonnegative integer features on Apple GPUs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "_tree_builder.h"

id<MTLDevice> mlx_tree_metal_device();
id<MTLLibrary> mlx_tree_library(id<MTLDevice>, const char*);

namespace {
using namespace mlx_tree;
using mlx_radius::Buffer;
using mlx_radius::DType;
using mlx_radius::get_buffer;

const char *shader = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Params { uint rows, features, classes, bins, begin, tile; };
template <bool root>
inline void histogram(device const float* x, device uchar* packed, device const int* y,
                      device const int* rows, device atomic_uint* hist, device atomic_uint* invalid,
                      constant Params& p, threadgroup atomic_uint* local, uint2 group, uint tid) {
    uint cells = p.tile * p.bins * p.classes;
    for (uint k = tid; k < cells; k += 256) atomic_store_explicit(local+k, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint first = group.y * 1024, count = min(1024u, p.rows - first);
    uint base_feature = group.x * p.tile;
    for (uint k = tid; k < count * p.tile; k += 256) {
        uint slot = k % p.tile, feature = base_feature + slot;
        if (feature >= p.features) continue;
        uint i = first + k / p.tile;
        uint row = root ? i : uint(rows[p.begin + i]);
        ulong offset = ulong(row) * p.features + feature;
        uint value;
        bool joint = p.bins * p.classes <= 256;
        if (root) {
            float v = x[offset];
            // Compare the round-trip bits so a nonzero subnormal cannot pass
            // as integer zero on hardware which flushes float arithmetic.
            if (!(v >= 0.0f && v < float(p.bins)) ||
                ((as_type<uint>(v) & 0x7fffffffU) && as_type<uint>(float(uint(v))) != as_type<uint>(v))) {
                atomic_store_explicit(invalid, 1u, memory_order_relaxed);
                continue;
            }
            value = uint(v)*p.classes + y[row];
            packed[offset] = uchar(joint ? value : uint(v));
        } else {
            value = packed[offset];
            if (!joint) value = value*p.classes + y[row];
        }
        atomic_fetch_add_explicit(local + slot*p.bins*p.classes+value, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base_cell = base_feature * p.bins * p.classes;
    uint valid_cells = min(p.tile, p.features-base_feature) * p.bins * p.classes;
    for (uint k = tid; k < valid_cells; k += 256) {
        uint v = atomic_load_explicit(local+k, memory_order_relaxed);
        if (v) atomic_fetch_add_explicit(hist+base_cell+k, v, memory_order_relaxed);
    }
}
#define HIST_ARGS device const float* x [[buffer(0)]], device uchar* packed [[buffer(1)]], \
    device const int* y [[buffer(2)]], device const int* rows [[buffer(3)]], \
    device atomic_uint* hist [[buffer(4)]], device atomic_uint* invalid [[buffer(5)]], \
    constant Params& p [[buffer(6)]], threadgroup atomic_uint* local [[threadgroup(0)]], \
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
kernel void pack_and_count(HIST_ARGS) { histogram<true>(x,packed,y,rows,hist,invalid,p,local,group,tid); }
kernel void count_rows(HIST_ARGS) { histogram<false>(x,packed,y,rows,hist,invalid,p,local,group,tid); }
)MSL";

struct HistDevice {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> root, child;

    HistDevice() {
        device = mlx_tree_metal_device();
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
    }
};

struct Work {
    int begin, n, depth, known, parent;
    bool left;
    std::vector<Index> total, hist;
};

class HistogramBuilder {
  public:
    HistogramBuilder(HistDevice &gpu, const float *x, const Index *labels, int n, int d, int classes,
                     int depth, int min_split, int min_leaf, unsigned seed, double min_gain, int bins)
        : gpu(gpu), n(n), d(d), classes(classes), depth_limit(depth), min_split(min_split),
          min_leaf(min_leaf), bins(bins), seed(seed), min_gain(min_gain),
          cells(std::size_t(d) * bins * classes), order(d), constants(d), candidates(d), thresholds(d) {
        const auto entries = std::size_t(n) * d;
        auto dev = gpu.device;
        if (entries > dev.maxBufferLength / sizeof(float) || cells > dev.maxBufferLength / sizeof(Index))
            throw std::bad_alloc();
        xbuf = [dev newBufferWithBytes:x
                                length:entries * sizeof(float)
                               options:MTLResourceStorageModeShared];
        coords = [dev newBufferWithLength:entries options:MTLResourceStorageModeShared];
        ybuf = [dev newBufferWithBytes:labels
                                length:n * sizeof(Index)
                               options:MTLResourceStorageModeShared];
        ids = [dev newBufferWithLength:n * sizeof(Index) options:MTLResourceStorageModeShared];
        sums = [dev newBufferWithLength:cells * sizeof(Index) options:MTLResourceStorageModeShared];
        invalid = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if (!xbuf || !coords || !ybuf || !ids || !sums || !invalid)
            throw std::bad_alloc();
        rows = static_cast<Index *>(ids.contents);
        y = static_cast<const Index *>(ybuf.contents);
        bytes = static_cast<const unsigned char *>(coords.contents);
        scratch_rows.resize(n);
        std::iota(rows, rows + n, 0);
        std::iota(order.begin(), order.end(), 0);
    }

    bool build() {
        Work root{0, n, 0, 0, -1, false, std::vector<Index>(classes), {}};
        for (int i = 0; i < n; ++i) {
            if (y[i] < 0 || y[i] >= classes)
                throw mlx_radius::InputError("invalid tree class index");
            ++root.total[y[i]];
        }
        if (!gpu_hist(root, true))
            return false;
        xbuf = nil; // Subsequent passes use the packed coordinates.
        std::vector<Work> stack;
        stack.push_back(std::move(root));
        while (!stack.empty()) {
            Work w = std::move(stack.back());
            stack.pop_back();
            const double impurity = node_gini(w);
            const int id = int(nodes.size());
            if (nodes.size() >= INT_MAX)
                throw std::bad_alloc();
            nodes.push_back({-1, -1, -2, w.n, -2., impurity});
            counts.insert(counts.end(), w.total.begin(), w.total.end());
            depth = std::max(depth, w.depth);
            if (w.parent >= 0)
                (w.left ? nodes[w.parent].left : nodes[w.parent].right) = id;
            if (terminal(w, impurity))
                continue;

            if (classes == 2) {
                for (int i = w.known; i < d; ++i)
                    score<2>(w, order[i]);
            } else {
                for (int i = w.known; i < d; ++i)
                    score<0>(w, order[i]);
            }
            const int f = select_feature(candidates, w.known, order, constants, seed);
            if (f < 0)
                continue;
            const Split split = candidates[f];
            const int nl = split.cut, nr = w.n - nl;
            const double gain =
                (double(w.n) / n) * std::fma(-double(nl) / w.n, split.left_gini,
                                             std::fma(-double(nr) / w.n, split.right_gini, impurity));
            if (gain + std::numeric_limits<double>::epsilon() < min_gain)
                continue;
            nodes[id].feature = f;
            nodes[id].threshold = thresholds[f];
            Work l{w.begin, nl, w.depth + 1, w.known, id, true, std::vector<Index>(classes), {}};
            Work r{w.begin + nl, nr, w.depth + 1, w.known, id, false, w.total, {}};
            const Index *column = w.hist.data() + std::size_t(f) * bins * classes;
            for (int b = 0; b <= thresholds[f]; ++b)
                for (int c = 0; c < classes; ++c)
                    l.total[c] += column[b * classes + c];
            for (int c = 0; c < classes; ++c)
                r.total[c] -= l.total[c];
            const bool left_active = !terminal(l, node_gini(l)),
                       right_active = !terminal(r, node_gini(r));
            if (left_active || right_active) {
                const int limit =
                    bins * classes <= 256 ? (int(thresholds[f]) + 1) * classes - 1 : int(thresholds[f]);
                int lpos = 0, rpos = nl;
                for (int j = 0; j < w.n; ++j) {
                    const int row = rows[w.begin + j];
                    const bool goes_left = bytes[std::size_t(row) * d + f] <= limit;
                    const int pos = goes_left ? lpos : rpos;
                    scratch_rows[pos] = row;
                    lpos += goes_left;
                    rpos += !goes_left;
                }
                std::copy_n(scratch_rows.begin(), w.n, rows + w.begin);
                // Histograms are exact integer counts. Accumulate only the
                // smaller child; subtraction recovers every bin of its sibling.
                Work &small = nl <= nr ? l : r;
                Work &large = nl <= nr ? r : l;
                histogram(small);
                if (nl <= nr ? right_active : left_active) {
                    large.hist = std::move(w.hist);
                    for (std::size_t k = 0; k < cells; ++k)
                        large.hist[k] -= small.hist[k];
                }
                if (!(nl <= nr ? left_active : right_active))
                    std::vector<Index>().swap(small.hist);
            }
            stack.push_back(std::move(r));
            stack.push_back(std::move(l));
        }
        return true;
    }

    std::vector<Node> nodes;
    std::vector<Index> counts;
    int depth = 0;

  private:
    double node_gini(const Work &w) const {
        std::int64_t squares = 0;
        for (Index mass : w.total)
            squares += std::int64_t(mass) * mass;
        return gini(squares, w.n);
    }
    bool terminal(const Work &w, double impurity) const {
        return w.depth >= depth_limit || w.n < min_split || w.n / 2 < min_leaf ||
               impurity <= std::numeric_limits<double>::epsilon();
    }
    template <int fixed_classes> void score(const Work &w, int f) {
        const int classes = fixed_classes ? fixed_classes : this->classes;
        const Index *h = w.hist.data() + std::size_t(f) * bins * classes;
        std::array<Index, 8> lc{};
        std::int64_t lsq = 0, rsq = 0;
        for (int m : w.total)
            rsq += std::int64_t(m) * m;
        int p = 0, occupied = 0, best_bin = -1;
        Split best;
        for (int b = 0; b < bins && p < w.n; ++b) {
            int bucket = 0;
            for (int c = 0; c < classes; ++c) {
                const auto m = std::int64_t(h[b * classes + c]);
                lsq += m * (2LL * lc[c] + m);
                rsq -= m * (2LL * (w.total[c] - lc[c]) - m);
                lc[c] += m;
                bucket += m;
            }
            if (!bucket)
                continue;
            ++occupied;
            p += bucket;
            if (p < min_leaf || w.n - p < min_leaf)
                continue;
            const double li = gini(lsq, p), ri = gini(rsq, w.n - p);
            const double proxy = std::fma(-double(w.n - p), ri, -p * li);
            if (proxy > best.score) {
                best = {proxy, p, li, ri};
                best_bin = b;
            }
        }
        if (occupied == 1)
            best.cut = -1;
        if (best_bin >= 0) {
            int next = best_bin + 1;
            while (std::all_of(h + next * classes, h + (next + 1) * classes,
                               [](Index v) { return v == 0; }))
                ++next;
            thresholds[f] = (best_bin + next) * .5;
        }
        candidates[f] = best;
    }

    bool gpu_hist(Work &w, bool root) {
        @autoreleasepool {
            const unsigned tile = std::min(8, 4096 / (bins * classes));
            struct {
                unsigned n, d, c, bins, begin, tile;
            } p{unsigned(w.n), unsigned(d), unsigned(classes), unsigned(bins), unsigned(w.begin), tile};
            auto cmd = [gpu.queue commandBuffer];
            auto clear = [cmd blitCommandEncoder];
            [clear fillBuffer:sums range:NSMakeRange(0, sums.length) value:0];
            [clear fillBuffer:invalid range:NSMakeRange(0, 4) value:0];
            [clear endEncoding];
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:root ? gpu.root : gpu.child];
            [enc setBuffer:root ? xbuf : coords offset:0 atIndex:0];
            [enc setBuffer:coords offset:0 atIndex:1];
            [enc setBuffer:ybuf offset:0 atIndex:2];
            [enc setBuffer:ids offset:0 atIndex:3];
            [enc setBuffer:sums offset:0 atIndex:4];
            [enc setBuffer:invalid offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc setThreadgroupMemoryLength:tile * bins * classes * 4 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((d + tile - 1) / tile,
                                                  (std::size_t(w.n) + 1023) / 1024, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                throw std::runtime_error(cmd.error.localizedDescription.UTF8String
                                             ?: "Metal histogram command failed");
            if (*static_cast<const unsigned *>(invalid.contents))
                return false;
            const Index *values = static_cast<const Index *>(sums.contents);
            w.hist.assign(values, values + cells);
            return true;
        }
    }

    void histogram(Work &w) {
        if (std::size_t(w.n) * d >= 512 * 1024) {
            gpu_hist(w, false);
        } else {
            w.hist.assign(cells, 0);
            for (int i = w.begin; i < w.begin + w.n; ++i) {
                const int row = rows[i], label = y[row];
                const auto *v = bytes + std::size_t(row) * d;
                Index *dst = w.hist.data();
                if (bins * classes <= 256) {
                    for (int f = 0; f < d; ++f, dst += bins * classes)
                        ++dst[v[f]];
                } else {
                    for (int f = 0; f < d; ++f, dst += bins * classes)
                        ++dst[v[f] * classes + label];
                }
            }
        }
    }

    HistDevice &gpu;
    int n, d, classes, depth_limit, min_split, min_leaf, bins;
    unsigned seed;
    double min_gain;
    std::size_t cells;
    std::vector<int> order, constants, scratch_rows;
    std::vector<Split> candidates;
    std::vector<double> thresholds;
    id<MTLBuffer> xbuf, coords, ybuf, ids, sums, invalid;
    Index *rows;
    const Index *y;
    const unsigned char *bytes;
};
} // namespace

PyObject *mlx_tree_hist_fit(PyObject *, PyObject *args) {
    PyObject *x_obj, *y_obj;
    int c, depth, split, leaf, bins;
    unsigned seed;
    double gain;
    if (!PyArg_ParseTuple(args, "OOiiiiIdi", &x_obj, &y_obj, &c, &depth, &split, &leaf, &seed, &gain,
                          &bins))
        return nullptr;
    Buffer x, y;
    if (!get_buffer(x_obj, x, false, "X", DType::f32, 2) ||
        !get_buffer(y_obj, y, false, "y", DType::i32, 1))
        return nullptr;
    if (x.dim(0) < 1 || x.dim(0) > INT_MAX || x.dim(1) < 1 || x.dim(1) > INT_MAX || c < 1 || c > 8 ||
        y.dim(0) != x.dim(0) || depth < 0 || split < 2 || leaf < 1 || bins < 2 || bins > 256 ||
        !(gain >= 0.) || std::size_t(x.dim(1)) * bins * c > UINT_MAX) {
        PyErr_SetString(PyExc_ValueError, "invalid histogram tree dimensions");
        return nullptr;
    }
    std::unique_ptr<HistogramBuilder> tree;
    bool supported = false;
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS @autoreleasepool {
        try {
            if (mlx_tree_metal_device()) {
                static HistDevice gpu;
                tree = std::make_unique<HistogramBuilder>(gpu, x.data<const float>(), y.data<const Index>(),
                                                          int(x.dim(0)), int(x.dim(1)), c, depth, split,
                                                          leaf, seed, gain, bins);
                supported = tree->build();
            }
        } catch (...) {
            error = std::current_exception();
        }
    }
    Py_END_ALLOW_THREADS if (error) return mlx_radius::raise_exception(error);
    if (!supported)
        Py_RETURN_NONE;
    return Py_BuildValue("y#y#i", reinterpret_cast<const char *>(tree->nodes.data()),
                         Py_ssize_t(tree->nodes.size() * sizeof(Node)),
                         reinterpret_cast<const char *>(tree->counts.data()),
                         Py_ssize_t(tree->counts.size() * sizeof(Index)), tree->depth);
}
