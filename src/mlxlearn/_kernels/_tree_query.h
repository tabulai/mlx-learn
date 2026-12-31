// Queries of trees and forests on the CPU: the nodes of a plan, the walk of many rows at once, the check of the
// coordinates and the number of threads. Shared by _tree_cpu_native.cpp and _forest_cpu_native.cpp.
#pragma once

#include "_tree_builder.h"

#include <atomic>
#include <numeric>

#pragma GCC visibility push(hidden)
namespace mlx_query {

using mlx_radius::InputError;
using mlx_tree::Index;
using mlx_tree::Node;

inline Node load_node(const char* packed, std::size_t id) noexcept {
    Node node;
    std::memcpy(&node, packed + id * sizeof(Node), sizeof(Node));
    return node;
}

// ---------------------------------------------------------------------------
// The shape of the trees
// ---------------------------------------------------------------------------

// Averages over the trees, as the training samples see them.
struct PathStats {
    double depth = 0.;           // splits on a path
    double minority_share = 0.;  // share of them at which a sample goes to the child with fewer samples
    double depth_cv = 0.;        // standard deviation of the path lengths / their mean
    int max_depth = 0;           // of the deepest tree
};

// Malformed trees stop early here and are rejected by place_nodes.
inline PathStats path_stats(const std::vector<const char*>& packed, const std::vector<std::size_t>& counts,
                            int workers) {
    const std::size_t trees = packed.size();
    std::vector<PathStats> each(trees);
    const double nodes = double(std::accumulate(counts.begin(), counts.end(), std::size_t(0)));
    mlx_radius::parallel_for(trees, workers, nodes * 4., [&](std::size_t t) {
        const std::size_t count = counts[t];
        std::vector<std::uint32_t> depth(count, 0u), minority(count, 0u);
        double sum = 0., squares = 0., turns = 0.;
        for (std::size_t id = 0; id < count; ++id) {
            const Node node = load_node(packed[t], id);
            if (node.left == -1) {
                const double length = double(depth[id]);
                sum += double(node.samples) * length;
                squares += double(node.samples) * length * length;
                turns += double(node.samples) * double(minority[id]);
                each[t].max_depth = std::max(each[t].max_depth, int(depth[id]));
                continue;
            }
            if (node.left <= Index(id) || node.right <= Index(id) || std::size_t(node.left) >= count ||
                std::size_t(node.right) >= count)
                break;
            const std::size_t l = std::size_t(node.left), r = std::size_t(node.right);
            depth[l] = depth[r] = depth[id] + 1u;
            const bool left_small = load_node(packed[t], l).samples < load_node(packed[t], r).samples;
            minority[l] = minority[id] + (left_small ? 1u : 0u);
            minority[r] = minority[id] + (left_small ? 0u : 1u);
        }
        const double root = std::max(1., double(load_node(packed[t], 0).samples));
        const double mean = sum / root;
        each[t].depth = mean;
        each[t].minority_share = turns / root;
        each[t].depth_cv = mean > 0. ? std::sqrt(std::max(0., squares / root - mean * mean)) / mean : 0.;
    });
    PathStats all;
    for (const PathStats& tree : each) {
        all.depth += tree.depth;
        all.minority_share += tree.minority_share;
        all.depth_cv += tree.depth_cv;
        all.max_depth = std::max(all.max_depth, tree.max_depth);
    }
    all.minority_share = all.depth > 0. ? all.minority_share / all.depth : 0.;
    all.depth /= double(trees);
    all.depth_cv /= double(trees);
    return all;
}

// ---------------------------------------------------------------------------
// The nodes of a plan
// ---------------------------------------------------------------------------

// Siblings are next to each other. A leaf is its own child and compares with NaN, so a row that has reached its leaf
// stays there.
// In the indexed regression plan, child and leaf instead hold the original
// left and right child indices. The traversal reports the original leaf index.
struct alignas(16) QueryNode {
    float threshold;       // largest float32 that goes left
    std::uint32_t column;  // feature
    std::uint32_t child;   // position of the left child in the plan; the right one follows it
    std::uint32_t leaf;    // leaf: where its result is. Branch: NAN_RIGHT if missing values go right, otherwise 0
};
static_assert(sizeof(QueryNode) == 16);
constexpr std::uint32_t NAN_RIGHT = 0x80000000u;

// Rows that go down together. Sixteen overlap enough independent steps to hide their latency.
constexpr int LANES = 16;

// Largest float32 that takes the left branch at a float64 threshold.
inline float left_threshold(double threshold) noexcept {
    const float f = float(threshold);
    return double(f) > threshold ? std::nextafter(f, -INFINITY) : f;
}

// Without a direction learned in training, missing values follow the child with more samples (the right one on ties).
inline bool missing_go_right(const char* packed, const Node& node) noexcept {
    return load_node(packed, std::size_t(node.left)).samples <= load_node(packed, std::size_t(node.right)).samples;
}

// Checks a packed tree and gives each node its place in a plan: siblings next to each other, their pairs in the order
// of the parents. Calls branch(id, node, place, place of the left child) or leaf(id, place) for every node.
template <class Branch, class Leaf>
inline void place_nodes(const char* packed, std::size_t count, std::uint32_t features, Branch branch, Leaf leaf) {
    constexpr std::uint32_t none = 0xffffffffu;
    std::vector<std::uint32_t> places(count, none);
    places[0] = 0u;
    std::uint32_t next = 1u;
    for (std::size_t id = 0; id < count; ++id) {
        const Node node = load_node(packed, id);
        const std::uint32_t place = places[id];
        if (place == none) throw InputError("unreachable tree nodes");
        if (node.left == -1) {
            if (node.right != -1) throw InputError("invalid leaf");
            leaf(id, place);
            continue;
        }
        const std::size_t l = std::size_t(node.left), r = std::size_t(node.right);
        if (node.left <= Index(id) || node.right <= Index(id) || l >= count || r >= count || l == r ||
            places[l] != none || places[r] != none || node.feature < 0 || std::uint32_t(node.feature) >= features ||
            std::isnan(node.threshold) || node.threshold == -INFINITY ||
            (std::isfinite(node.threshold) && std::abs(node.threshold) > std::numeric_limits<float>::max()))
            throw InputError("invalid tree node");
        places[l] = next;
        places[r] = next + 1u;
        branch(id, node, place, next);
        next += 2u;
    }
}

// ---------------------------------------------------------------------------
// The walk
// ---------------------------------------------------------------------------

// How many steps take every row to its leaf, or -1 to look for the end on the way. Trees of little or even depth take a
// fixed number, because the end of a loop costs a mispredicted branch.
inline int fixed_steps(int max_depth, double path_depth) noexcept {
    return max_depth <= 8 || max_depth <= 2. * path_depth ? max_depth : -1;
}

// The next position of a row whose value at the feature of `node` is `raw`. Coordinates are compared at float32
// precision.
template <bool finite, bool indexed = false, class T>
__attribute__((always_inline)) inline std::uint32_t next_position(const QueryNode& node, T raw) noexcept {
    const float value = float(raw);
    std::uint32_t right = value > node.threshold;
    if constexpr (!finite) right |= std::uint32_t(value != value) & (node.leaf >> 31);
    if constexpr (indexed) return right ? node.leaf & ~NAN_RIGHT : node.child;
    return node.child + right;
}

// Moves LANES pairs of a row and a tree from the positions `at` to those of their leaves; row(lane) points to the
// values of a row. All of it must be inlined, so that the positions stay in registers.
template <bool finite, bool indexed = false, class Row>
__attribute__((always_inline)) inline void walk(const QueryNode* __restrict nodes, std::uint32_t (&at)[LANES], Row row,
                                                int steps) noexcept {
    const auto next = [&](int lane) __attribute__((always_inline)) {
        const QueryNode& node = nodes[at[lane]];
        return next_position<finite, indexed>(node, row(lane)[node.column]);
    };
    const auto step = [&]() __attribute__((always_inline)) {
#pragma clang loop unroll(full)
        for (int lane = 0; lane < LANES; ++lane) at[lane] = next(lane);
    };
    if (steps >= 0) {
        for (; steps > 0; --steps) step();
        return;
    }
    std::uint32_t moved;
    do {
        step();
        step();
        moved = 0;
#pragma clang loop unroll(full)
        for (int lane = 0; lane < LANES; ++lane) {
            const std::uint32_t to = next(lane);
            moved |= to ^ at[lane];
            at[lane] = to;
        }
    } while (moved);
}

// Nanoseconds for one row to go down one tree of a plan, fitted to random forests on one thread of an M4 Max. Together
// with the results that are added up, four of five forests took .8 to 1.2 of the estimate. The step at the root is
// almost free, because all rows share it.
inline double walk_ns(const PathStats& shape, double tree_bytes, double row_bytes) noexcept {
    const double longest = std::min(double(shape.max_depth), shape.depth * (1. + 1.8 * shape.depth_cv));
    const double steps = fixed_steps(shape.max_depth, shape.depth) >= 0 ? shape.max_depth : longest + 3.5;
    return .2 + std::max(0., steps - 1.) * (.35 + .08 * std::max(0., std::log2(tree_bytes / double(32 << 10))) +
                                            .045 * std::max(0., std::log2(row_bytes / 256.)));
}

// Collects pairs of a row and a tree and walks them as soon as there are enough. Calls leaf(row, tree, position) for
// each, in the order in which they were added.
template <bool finite, class T, class Leaf, bool indexed = false>
class PairWalk {
public:
    PairWalk(const QueryNode* nodes, int steps, Leaf& leaf) : nodes_(nodes), steps_(steps), leaf_(leaf) {}
    void add(const T* values, std::uint32_t root, std::ptrdiff_t row, std::uint32_t tree) {
        at_[used_] = root;
        values_[used_] = values;
        row_[used_] = row;
        tree_[used_] = tree;
        if (++used_ == LANES) finish();
    }
    void finish() {
        if (used_ == 0) return;
        for (int lane = used_; lane < LANES; ++lane) {
            at_[lane] = at_[0];
            values_[lane] = values_[0];
        }
        const T* const* values = values_;
        walk<finite, indexed>(nodes_, at_, [=](int lane) __attribute__((always_inline)) { return values[lane]; }, steps_);
        for (int lane = 0; lane < used_; ++lane) leaf_(row_[lane], tree_[lane], at_[lane]);
        used_ = 0;
    }

private:
    const QueryNode* nodes_;
    int steps_;
    Leaf& leaf_;
    int used_ = 0;
    std::uint32_t at_[LANES];
    const T* values_[LANES];
    std::ptrdiff_t row_[LANES];
    std::uint32_t tree_[LANES];
};

// Sends every row down every tree and calls leaf(row, tree, position), for each row in the order of the trees. LANES
// rows at a time go down one tree after the other. A row that is left over goes down LANES trees at a time.
template <bool finite, bool indexed = false, class T, class Leaf>
inline void walk_trees(const QueryNode* __restrict nodes, const std::uint32_t* __restrict roots, std::uint32_t trees,
                       const T* __restrict data, std::ptrdiff_t rows, std::ptrdiff_t features, int steps, Leaf leaf) {
    const std::ptrdiff_t whole = rows - rows % LANES;
    for (std::uint32_t tree = 0; whole > 0 && tree < trees; ++tree) {
        const QueryNode root = nodes[roots[tree]];
        const T* next = data;
        for (std::ptrdiff_t first = 0; first < whole; first += LANES) {
            std::uint32_t at[LANES];
            const T* values[LANES];
            for (int lane = 0; lane < LANES; ++lane, next += features) values[lane] = next;
#pragma clang loop unroll(full)
            for (int lane = 0; lane < LANES; ++lane)
                at[lane] = next_position<finite, indexed>(root, values[lane][root.column]);
            walk<finite, indexed>(nodes, at, [&](int lane) __attribute__((always_inline)) { return values[lane]; },
                         steps > 0 ? steps - 1 : steps);
            for (int lane = 0; lane < LANES; ++lane) leaf(first + lane, tree, at[lane]);
        }
    }
    PairWalk<finite, T, Leaf, indexed> pairs(nodes, steps, leaf);
    for (std::ptrdiff_t row = whole; row < rows; ++row) {
        const T* values = data + row * features;
        std::uint32_t tree = 0;
        for (; trees - tree >= LANES; tree += LANES) {
            std::uint32_t at[LANES];
            std::copy_n(roots + tree, LANES, at);
            walk<finite, indexed>(nodes, at, [=](int) __attribute__((always_inline)) { return values; }, steps);
            for (int lane = 0; lane < LANES; ++lane) leaf(row, tree + std::uint32_t(lane), at[lane]);
        }
        for (; tree < trees; ++tree) pairs.add(values, roots[tree], row, tree);
    }
    pairs.finish();
}

// ---------------------------------------------------------------------------
// Coordinates, blocks and threads
// ---------------------------------------------------------------------------

// Whether all values are finite as float32, including those of features that no tree reads. Doubles are converted
// first, so that the limit is exactly that of the coordinates the trees compare.
template <class T>
inline bool finite_coordinates(const T* values, std::size_t size) noexcept {
    std::size_t pos = 0;
#if defined(__aarch64__)
    uint32x4_t largest = vdupq_n_u32(0);
    const uint32x4_t magnitude = vdupq_n_u32(0x7fffffffU);
    const auto load = [&](std::size_t at) noexcept {
        float32x4_t v;
        if constexpr (std::is_same_v<T, float>) v = vld1q_f32(values + at);
        else v = vcombine_f32(vcvt_f32_f64(vld1q_f64(values + at)), vcvt_f32_f64(vld1q_f64(values + at + 2)));
        return vandq_u32(vreinterpretq_u32_f32(v), magnitude);
    };
    constexpr int groups = std::is_same_v<T, float> ? 4 : 2;
    uint32x4_t group[groups];
    for (auto& g : group) g = largest;
    for (; size - pos >= 4 * groups; pos += 4 * groups)
        for (int g = 0; g < groups; ++g) group[g] = vmaxq_u32(group[g], load(pos + 4 * std::size_t(g)));
    for (const auto& g : group) largest = vmaxq_u32(largest, g);
    for (; size - pos >= 4; pos += 4) largest = vmaxq_u32(largest, load(pos));
    if (vmaxvq_u32(largest) >= 0x7f800000U) return false;
#endif
    for (; pos < size; ++pos)
        if (!std::isfinite(static_cast<float>(values[pos]))) return false;
    return true;
}

// How a query is divided: `tasks` blocks of `rows` rows (the last one may be shorter) on `threads` threads.
struct Split {
    std::size_t tasks, threads;
    std::ptrdiff_t rows;
};

// Threads for a query that takes `ns` nanoseconds on one thread, measured on M4 Max with queries of random forests in a
// loop and .3 ms apart. The results do not depend on it. A block has at most `most` rows; several threads get at least
// three blocks each, so that those which wake late have less to do.
inline Split split_rows(std::ptrdiff_t rows, double ns, int workers, std::ptrdiff_t most) noexcept {
    const int wanted = ns < 18e3 ? 1 : ns < 35e3 ? 4 : ns < 70e3 ? 6 : ns < 400e3 ? 8 : ns < 1e6 ? 12 : workers;
    const int threads = std::max(1, std::min(wanted, workers));
    std::ptrdiff_t block = most;
    if (threads > 1) {
        block = (rows + 3 * threads - 1) / (3 * threads);
        if (block > LANES / 2) block = (block + LANES - 1) / LANES * LANES;
        block = std::clamp<std::ptrdiff_t>(block, 1, most);
    }
    return {std::size_t((rows + block - 1) / block), std::size_t(threads), block};
}

// Rows whose coordinates and `sums` results fit the first cache level, a multiple of LANES.
inline double cached_rows(double row_bytes, double sums) noexcept {
    return std::floor(std::clamp(double(96 << 10) / (row_bytes + 8. * sums), 64., 8192.) / LANES) * LANES;
}

// A value that the first query to need it makes. Threads may do so at the same time, and the first result is kept.
// There is no lock that a child process forked meanwhile could wait for.
template <class T>
class Lazy {
public:
    Lazy() = default;
    Lazy(const Lazy&) = delete;
    Lazy& operator=(const Lazy&) = delete;
    ~Lazy() { delete value_.load(std::memory_order_acquire); }
    const T* get() const noexcept { return value_.load(std::memory_order_acquire); }
    template <class Make>
    const T& get(Make make) {
        if (const T* ready = get()) return *ready;
        auto own = std::make_unique<T>(make());
        T* first = nullptr;
        if (value_.compare_exchange_strong(first, own.get(), std::memory_order_acq_rel)) return *own.release();
        return *first;
    }

private:
    std::atomic<T*> value_{nullptr};
};

}  // namespace mlx_query
#pragma GCC visibility pop
