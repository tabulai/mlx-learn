// Query plans of forests: their two layouts, the choice between them, their construction, and queries of dense and
// sparse rows. Coordinates are compared at float32 precision, also when the caller supplies doubles.
#pragma once
#include "_forest_builder.h"
#include "_tree_query.h"

#include <mutex>

#pragma GCC visibility push(hidden)
namespace mlx_forest {

using mlx_query::PathStats;
using mlx_query::QueryNode;
using mlx_query::load_node;
using mlx_radius::run_tasks;

// ---------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------

// A plan holds the nodes of all trees one tree after the other, in one of two layouts.
//
// In `nodes`, siblings are next to each other, and many rows go down together without a branch, see _tree_query.h.
//
// In preorder, `paths`, the child with more training samples, the hot one, follows its parent. A row that mostly goes
// to the hot child reads memory in order, and the processor runs ahead of its comparisons. Sparse queries always use
// this layout, dense ones where the paths are long and lopsided (see preorder_pays).
struct PathNode {
    std::uint32_t column;  // branch: feature; leaf: LEAF | its number in the tree
    std::uint32_t child;   // branch: NAN_COLD | position of the cold child in the tree << 1 | HOT_RIGHT
                           // leaf: the same as `leaf` of a QueryNode
    float threshold;       // branch: largest float32 that goes left
};

constexpr std::uint32_t LEAF = 0x80000000u;
// (value > threshold) XOR child has bit 0 set exactly when the row goes to the cold child.
constexpr std::uint32_t NAN_COLD = 0x80000000u, HOT_RIGHT = 1u;
constexpr std::uint32_t COLD_MASK = 0x3fffffffu;  // after shifting right by one

// Layout requests for prepare_query.
enum : int { kLayoutSiblings = 0, kLayoutPreorder = 1, kLayoutAuto = 2 };

// Long and lopsided paths of very different length: found with random forests on an M4 Max, where preorder then took
// .5 to 1.3 of the time of the other layout.
inline bool preorder_pays(const PathStats& stats) noexcept {
    return stats.depth >= 14. && stats.minority_share <= .06 * stats.depth_cv;
}

struct ForestCpuPlan {
    std::uint32_t n_trees = 0;
    std::uint32_t n_features = 0;
    // Values per leaf: class probabilities, or in regression the mean of each output. Queries average them over trees.
    std::uint32_t n_classes = 0;
    bool regression = false;
    bool preorder = false;
    PathStats stats;
    std::vector<std::uint32_t> roots;  // position of each tree's first node
    // The parallel builder fills these before it publishes the plan. Avoid zeroing them on the calling thread.
    RawVector<QueryNode> nodes;
    RawVector<PathNode> paths;
    // n_classes values per row. Rows of leaves with a single class are shared: `leaf` is then the number of the class.
    // Up to MAX_UNIT_ROWS classes the table starts with these rows; above, it leaves them out.
    RawVector<double> values;
    std::uint32_t left_out = 0;
    static constexpr std::uint32_t MAX_UNIT_ROWS = 16;

    // The packed trees, and the number of the node at each position of `nodes` in its own tree. Only queries for
    // leaves need the numbers.
    PyObject* trees = nullptr;
    std::vector<const char*> packed;
    std::vector<std::size_t> counts;
    mutable mlx_query::Lazy<RawVector<std::uint32_t>> numbers;

    // A one-class classifier: every probability is 1 without visiting a tree.
    bool constant() const noexcept { return n_classes == 1 && !regression; }
    std::size_t size() const noexcept { return preorder ? paths.size() : nodes.size(); }
    std::size_t bytes() const noexcept { return nodes.size() * sizeof(QueryNode) + paths.size() * sizeof(PathNode); }
};

// The child of a preorder branch that follows it in memory: the one with more training samples (the left one on ties).
inline bool hot_child_is_right(const char* bytes, const Node& node) noexcept {
    return load_node(bytes, std::size_t(node.right)).samples > load_node(bytes, std::size_t(node.left)).samples;
}

// The trees and the values of their leaves as Python holds them.
struct PackedForest {
    std::vector<const char*> nodes;
    std::vector<std::size_t> counts;
    // One of these per tree. Probabilities or means per node; else class counts, or in regression sums and a weight.
    std::vector<const double*> values, sums;
    std::vector<const std::int32_t*> samples;
    // Directions of missing values learned in training (1 = left), or null: they follow the child with more samples.
    std::vector<const std::uint8_t*> missing;
};

inline void build_plan(ForestCpuPlan& plan, const PackedForest& forest, int layout, int workers) {
    const std::size_t trees = forest.nodes.size(), k = plan.n_classes;
    plan.stats = mlx_query::path_stats(forest.nodes, forest.counts, workers);
    plan.preorder = layout == kLayoutAuto ? preorder_pays(plan.stats) : layout == kLayoutPreorder;
    plan.roots.resize(trees);
    std::size_t total = 0, total_leaves = 0;
    std::vector<std::size_t> first_leaf(trees);
    for (std::size_t t = 0; t < trees; ++t) {
        plan.roots[t] = std::uint32_t(total);
        first_leaf[t] = total_leaves;
        total += forest.counts[t];
        total_leaves += (forest.counts[t] + 1) / 2;
    }
    if (plan.preorder) plan.paths.resize(total);
    else plan.nodes.resize(total);
    const std::size_t shared = plan.regression ? 0 : k;
    plan.left_out = shared > ForestCpuPlan::MAX_UNIT_ROWS ? std::uint32_t(shared) : 0u;
    // Rows that are not used are never touched.
    plan.values.resize((shared - plan.left_out + total_leaves) * k);
    for (std::size_t c = 0; plan.left_out == 0 && c < shared; ++c)
        for (std::size_t j = 0; j < k; ++j) plan.values[c * k + j] = c == j ? 1. : 0.;

    parallel_for(trees, workers, double(total) * 18., [&](std::size_t t) {
        const char* bytes = forest.nodes[t];
        const std::size_t count = forest.counts[t];
        const std::uint32_t root = plan.roots[t];
        std::size_t leaf = shared + first_leaf[t];
        const std::size_t leaf_end = leaf + (count + 1) / 2;

        const auto leaf_values = [&](std::size_t id, double* out) noexcept {
            const auto fractions = [&](const auto* of, double all) {
                for (std::size_t c = 0; c < k; ++c) out[c] = double(of[c]) / all;
            };
            const auto shares = [&](const auto* of) { fractions(of, std::accumulate(of, of + k, 0.)); };
            if (forest.values[t]) std::copy_n(forest.values[t] + id * k, k, out);
            else if (plan.regression) fractions(forest.sums[t] + id * (k + 1), forest.sums[t][id * (k + 1) + k]);
            else if (forest.sums[t]) shares(forest.sums[t] + id * k);
            else shares(forest.samples[t] + id * k);
        };
        // Row of a leaf's values.
        const auto place_leaf = [&](std::size_t id) {
            if (leaf >= leaf_end) throw InputError("invalid leaf count");
            double* out = plan.values.data() + (leaf - plan.left_out) * k;
            leaf_values(id, out);
            if (shared) {
                const std::size_t largest = std::size_t(std::max_element(out, out + k) - out);
                std::size_t others = 0;
                for (std::size_t c = 0; c < k; ++c) others += out[c] != 0.;
                if (others == 1 && out[largest] == 1.) return std::uint32_t(largest);
            }
            return std::uint32_t(leaf++);
        };

        // Preorder positions, hot child first. place_nodes reports malformed trees.
        std::vector<std::uint32_t> position;
        if (plan.preorder) {
            if (count > std::size_t(COLD_MASK)) throw InputError("tree too large for a preorder plan");
            position.assign(count, 0u);
            std::vector<std::uint32_t> stack{0u};
            std::uint32_t next = 0;
            while (!stack.empty() && next < count) {
                const std::uint32_t id = stack.back();
                stack.pop_back();
                position[id] = next++;
                const Node node = load_node(bytes, id);
                if (node.left == -1) continue;
                if (node.left <= Index(id) || node.right <= Index(id) || std::size_t(node.left) >= count ||
                    std::size_t(node.right) >= count)
                    break;
                const bool hot_right = hot_child_is_right(bytes, node);
                stack.push_back(std::uint32_t(hot_right ? node.left : node.right));
                stack.push_back(std::uint32_t(hot_right ? node.right : node.left));
            }
        }

        mlx_query::place_nodes(bytes, count, plan.n_features,
            [&](std::size_t id, const Node& node, std::uint32_t place, std::uint32_t child) {
                const bool nan_right = forest.missing[t] ? !forest.missing[t][id]
                                                         : mlx_query::missing_go_right(bytes, node);
                const auto column = std::uint32_t(node.feature);
                const float threshold = mlx_query::left_threshold(node.threshold);
                if (!plan.preorder) {
                    plan.nodes[root + place] = {threshold, column, root + child, nan_right ? mlx_query::NAN_RIGHT : 0u};
                    return;
                }
                const bool hot_right = hot_child_is_right(bytes, node);
                const std::uint32_t cold = position[std::size_t(hot_right ? node.left : node.right)];
                plan.paths[root + position[id]] = {
                    column, (cold << 1) | (nan_right != hot_right ? NAN_COLD : 0u) | (hot_right ? HOT_RIGHT : 0u),
                    threshold};
            },
            [&](std::size_t id, std::uint32_t place) {
                const std::uint32_t row = place_leaf(id);
                if (plan.preorder) plan.paths[root + position[id]] = {LEAF | std::uint32_t(id), row, 0.f};
                else plan.nodes[root + place] = {std::numeric_limits<float>::quiet_NaN(), 0u, root + place, row};
            });
    });
}

// ---------------------------------------------------------------------------
// Walks
// ---------------------------------------------------------------------------

// Next node in a preorder tree, from branch `at` and the row's value at its feature.
template <bool finite, class T>
inline const PathNode* path_step(const PathNode* tree, const PathNode* at, T value) noexcept {
    const std::uint32_t child = at->child;
    std::uint32_t go = std::uint32_t(float(value) > at->threshold) ^ child;
    if constexpr (!finite) {
        if (value != value) go = child >> 31;
    }
    // A predictable branch (rows mostly take the hot child) lets the core run
    // ahead down the chain before the comparisons resolve. The empty asm keeps
    // the compiler from turning the branch into a conditional select, which
    // would make every step wait for its comparison (about 6x slower).
    if (__builtin_expect((go & 1u) != 0u, 0)) {
        std::uint32_t far = (child >> 1) & COLD_MASK;
        __asm__ volatile("" : "+r"(far));
        return tree + far;
    }
    return at + 1;
}

// Leaf reached by one row in a preorder tree.
template <bool finite, class T>
inline const PathNode& path_leaf(const PathNode* __restrict tree, const T* __restrict row) noexcept {
    const PathNode* at = tree;
    while (!(at->column & LEAF)) at = path_step<finite>(tree, at, row[at->column]);
    return *at;
}

// Preorder trees that go together, about 1 MB of them, so that they stay in the cache while all rows of a block pass.
inline std::uint32_t slab_trees(const ForestCpuPlan& plan) noexcept {
    const std::size_t tree = std::max<std::size_t>(16, plan.bytes() / plan.n_trees);
    return std::uint32_t(std::clamp<std::size_t>((1u << 20) / tree, 1, plan.n_trees));
}

inline int walk_steps(const ForestCpuPlan& plan) noexcept {
    return mlx_query::fixed_steps(plan.stats.max_depth, plan.stats.depth);
}

// Sends every row down every tree and calls leaf(row, tree, node), for each row in the order of the trees.
template <bool finite, class T, class Leaf>
void each_leaf(const ForestCpuPlan& plan, const T* x, Py_ssize_t rows, Leaf leaf) {
    const auto features = Py_ssize_t(plan.n_features);
    if (!plan.preorder) {
        const QueryNode* nodes = plan.nodes.data();
        mlx_query::walk_trees<finite>(
            nodes, plan.roots.data(), plan.n_trees, x, rows, features, walk_steps(plan),
            [=](std::ptrdiff_t row, std::uint32_t tree, std::uint32_t at) { leaf(row, tree, nodes[at]); });
        return;
    }
    const std::uint32_t slab = slab_trees(plan);
    for (std::uint32_t first = 0; first < plan.n_trees; first += slab) {
        const std::uint32_t last = std::min(first + slab, plan.n_trees);
        for (Py_ssize_t row = 0; row < rows; ++row)
            for (std::uint32_t tree = first; tree < last; ++tree)
                leaf(row, tree, path_leaf<finite>(plan.paths.data() + plan.roots[tree], x + row * features));
    }
}

// Sends single rows down single trees: calls rows(walk), which calls walk(values, row, tree), and then
// leaf(row, tree, node) in the same order.
template <bool finite, class Leaf, class Rows>
void each_leaf_of(const ForestCpuPlan& plan, Leaf leaf, Rows rows) {
    if (plan.preorder) {
        auto walk = [&](const float* values, Py_ssize_t row, std::uint32_t tree) {
            leaf(row, tree, path_leaf<finite>(plan.paths.data() + plan.roots[tree], values));
        };
        rows(walk);
        return;
    }
    const QueryNode* nodes = plan.nodes.data();
    auto found = [=](std::ptrdiff_t row, std::uint32_t tree, std::uint32_t at) { leaf(row, tree, nodes[at]); };
    mlx_query::PairWalk<finite, float, decltype(found)> pairs(nodes, walk_steps(plan), found);
    auto walk = [&](const float* values, Py_ssize_t row, std::uint32_t tree) {
        pairs.add(values, plan.roots[tree], row, tree);
    };
    rows(walk);
    pairs.finish();
}

// Finds the number of a leaf in its tree. Of a plan in preorder the leaves hold it, otherwise see leaf_numbers.
struct LeafNumbers {
    const QueryNode* nodes = nullptr;
    const std::uint32_t* numbers = nullptr;
    Py_ssize_t operator()(const QueryNode& node) const noexcept { return Py_ssize_t(numbers[&node - nodes]); }
    Py_ssize_t operator()(const PathNode& node) const noexcept { return Py_ssize_t(node.column & ~LEAF); }
};

// The number of each of `nodes` in its tree, found at the first query for leaves, or null for a plan in preorder.
inline const std::uint32_t* leaf_numbers(const ForestCpuPlan& plan, int workers) {
    if (plan.preorder) return nullptr;
    return plan.numbers.get([&] {
        RawVector<std::uint32_t> numbers;
        numbers.resize(plan.nodes.size());
        parallel_for(plan.n_trees, workers, double(plan.nodes.size()) * 8., [&](std::size_t t) {
            std::uint32_t* of = numbers.data() + plan.roots[t];
            mlx_query::place_nodes(plan.packed[t], plan.counts[t], plan.n_features,
                [](std::size_t, const Node&, std::uint32_t, std::uint32_t) {},
                [&](std::size_t id, std::uint32_t place) { of[place] = std::uint32_t(id); });
        });
        return numbers;
    }).data();
}

inline std::uint32_t values_row(const QueryNode& node) noexcept { return node.leaf; }
inline std::uint32_t values_row(const PathNode& node) noexcept { return node.child; }

// Adds the values of leaves to the sums of rows. K is their number where the compiler knows it, otherwise 0. Loops hold
// a copy, so that nothing has to be read again for every leaf.
template <int K>
class LeafSums {
public:
    LeafSums(const ForestCpuPlan& plan, double* sums)
        : values_(plan.values.data()), sums_(sums), k_(plan.n_classes), left_out_(plan.left_out) {}
    template <class LeafNode>
    void operator()(std::ptrdiff_t row, const LeafNode& node) const noexcept {
        const std::size_t k = K > 0 ? std::size_t(K) : k_;
        double* __restrict sums = sums_ + std::size_t(row) * k;
        std::uint32_t of = values_row(node);
        if constexpr (K == 0) {
            if (of < left_out_) {
                sums[of] += 1.;
                return;
            }
            of -= left_out_;
        }
        const double* __restrict values = values_ + std::size_t(of) * k;
        for (std::size_t c = 0; c < k; ++c) sums[c] += values[c];
    }

private:
    const double* values_;
    double* sums_;
    std::size_t k_;
    std::uint32_t left_out_;
};

// Calls run(K) with K for LeafSums.
template <class Run>
inline void with_width(std::uint32_t k, Run run) {
    if (k == 1) run(std::integral_constant<int, 1>{});
    else if (k == 2) run(std::integral_constant<int, 2>{});
    else run(std::integral_constant<int, 0>{});
}

// ---------------------------------------------------------------------------
// Queries
// ---------------------------------------------------------------------------

struct ForestOutput {
    int mode;            // 0: probabilities or means, 1: classes, 2: numbers of the leaves
    const char* labels;  // mode 1: label of each class, or null for its number
    std::size_t width;   // bytes per label
    char* data;
};

// Averages the values of the leaves that a block of rows reaches, or finds the class with the largest average.
// add(sums) adds the values to the sums of the rows. scikit-learn divides before argmax: comparing the sums or
// multiplying by a reciprocal can change which class wins a tie after float64 rounding.
template <class Add>
inline void average_rows(const ForestCpuPlan& plan, Py_ssize_t first, Py_ssize_t rows, const ForestOutput& out,
                         Add add) {
    const std::size_t k = plan.n_classes, size = std::size_t(rows) * k;
    const double count = double(plan.n_trees);
    if (out.mode == 0) {
        double* sums = reinterpret_cast<double*>(out.data) + std::size_t(first) * k;
        std::fill_n(sums, size, plan.constant() ? 1. : 0.);
        if (plan.constant()) return;
        add(sums);
        for (std::size_t j = 0; j < size; ++j) sums[j] /= count;
        return;
    }
    std::vector<double> sums(size, 0.);
    if (!plan.constant()) add(sums.data());
    for (Py_ssize_t i = 0; i < rows; ++i) {
        const double* p = sums.data() + std::size_t(i) * k;
        std::size_t best = 0;
        double largest = p[0] / count;
        for (std::size_t c = 1; c < k; ++c) {
            const double value = p[c] / count;
            if (value > largest) { largest = value; best = c; }
        }
        const std::size_t row = std::size_t(first + i);
        if (out.labels) std::memcpy(out.data + row * out.width, out.labels + best * out.width, out.width);
        else reinterpret_cast<Py_ssize_t*>(out.data)[row] = Py_ssize_t(best);
    }
}

// Nanoseconds to send one row down one tree and to add up its values.
inline double visit_ns(const ForestCpuPlan& plan, double row_bytes) noexcept {
    if (plan.constant()) return 0.;
    const double k = plan.n_classes, sums = std::min(.2 * k, 1.6 + .1 * k);
    if (plan.preorder) return sums + plan.stats.depth * (.5 + 8.5 * plan.stats.minority_share);
    return sums + mlx_query::walk_ns(plan.stats, double(plan.bytes()) / plan.n_trees, row_bytes);
}

// How to divide a query of rows of `row_bytes` bytes; the check of their coordinates is part of the estimate. The rows
// of a block and their sums fit the first cache level, unless the trees do not stay in the second one: then the more
// rows go down a tree at once, the less often it is loaded.
inline mlx_query::Split divide(const ForestCpuPlan& plan, Py_ssize_t rows, double row_bytes, bool labels,
                               int workers) noexcept {
    const double ns = plan.n_trees * visit_ns(plan, row_bytes) + (labels ? .9 : .2) * plan.n_classes +
                      .013 * row_bytes;
    double most = mlx_query::cached_rows(row_bytes, plan.n_classes);
    if (plan.preorder) most = std::clamp(double(256 << 10) / row_bytes, 4., 256.);
    else if (plan.bytes() > (8u << 20)) most = std::min(10. * most, 8192.);
    return mlx_query::split_rows(rows, double(rows) * ns, workers, Py_ssize_t(most));
}

// Returns false if `finite` holds and a coordinate is not.
template <bool finite, class T>
bool query_dense(const ForestCpuPlan& plan, const T* data, Py_ssize_t rows, const ForestOutput& out, int workers) {
    const auto features = Py_ssize_t(plan.n_features);
    const auto split = divide(plan, rows, double(features) * sizeof(T), out.mode == 1, workers);
    const std::uint32_t* numbers = out.mode == 2 ? leaf_numbers(plan, workers) : nullptr;
    std::atomic<bool> valid{true};
    run_tasks(split.tasks, split.threads, [&](std::size_t task) {
        const Py_ssize_t first = Py_ssize_t(task) * split.rows, m = std::min(split.rows, rows - first);
        const T* x = data + first * features;
        if constexpr (finite) {
            if (!mlx_query::finite_coordinates(x, std::size_t(m * features))) {
                valid.store(false, std::memory_order_relaxed);
                return;
            }
        }
        if (out.mode == 2) {
            auto* leaves = reinterpret_cast<Py_ssize_t*>(out.data) + first * plan.n_trees;
            const auto trees = std::ptrdiff_t(plan.n_trees);
            const LeafNumbers number{plan.nodes.data(), numbers};
            each_leaf<finite>(plan, x, m, [=](std::ptrdiff_t row, std::uint32_t tree, const auto& node) {
                leaves[row * trees + tree] = number(node);
            });
            return;
        }
        average_rows(plan, first, m, out, [&](double* sums) {
            with_width(plan.n_classes, [&](auto k) {
                const LeafSums<k> add(plan, sums);
                each_leaf<finite>(plan, x, m, [=](std::ptrdiff_t row, std::uint32_t, const auto& node) {
                    add(row, node);
                });
            });
        });
    });
    return valid.load(std::memory_order_relaxed);
}

// Rows of a canonical CSR matrix, on a preorder plan. Each slab of trees scatters a row into a zeroed buffer and clears
// it afterwards: lookups cost one load, and the matrix is never densified. Most coordinates are zero and take the hot
// child. Sparse queries hold no missing values.
inline void query_sparse(const ForestCpuPlan& plan, const float* data, const std::int32_t* indices,
                         const std::int64_t* indptr, Py_ssize_t rows, const ForestOutput& out, int workers) {
    const std::uint32_t slab = slab_trees(plan);
    const double scatter = 2. * double(indptr[rows] - indptr[0]) * ((plan.n_trees + slab - 1) / slab);
    const double walk = double(rows) * plan.n_trees * visit_ns(plan, 1.);
    const auto split = mlx_query::split_rows(rows, walk + scatter, workers, 256);
    std::mutex mutex;
    std::vector<std::vector<float>> buffers;
    run_tasks(split.tasks, split.threads, [&](std::size_t task) {
        const Py_ssize_t first = Py_ssize_t(task) * split.rows, m = std::min(split.rows, rows - first);
        std::vector<float> dense;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!buffers.empty()) {
                dense = std::move(buffers.back());
                buffers.pop_back();
            }
        }
        dense.resize(plan.n_features, 0.f);
        const auto each = [&](auto leaf) {
            for (std::uint32_t begin = 0; begin < plan.n_trees; begin += slab) {
                const std::uint32_t end = std::min(begin + slab, plan.n_trees);
                for (Py_ssize_t row = 0; row < m; ++row) {
                    const std::int64_t from = indptr[first + row], to = indptr[first + row + 1];
                    for (std::int64_t j = from; j < to; ++j) dense[std::size_t(indices[j])] = data[j];
                    for (std::uint32_t tree = begin; tree < end; ++tree)
                        leaf(row, tree, path_leaf<true>(plan.paths.data() + plan.roots[tree], dense.data()));
                    for (std::int64_t j = from; j < to; ++j) dense[std::size_t(indices[j])] = 0.f;
                }
            }
        };
        if (out.mode == 2) {
            auto* leaves = reinterpret_cast<Py_ssize_t*>(out.data) + first * plan.n_trees;
            each([&](Py_ssize_t row, std::uint32_t tree, const PathNode& node) {
                leaves[row * plan.n_trees + tree] = LeafNumbers{}(node);
            });
        } else {
            average_rows(plan, first, m, out, [&](double* sums) {
                with_width(plan.n_classes, [&](auto k) {
                    const LeafSums<k> add(plan, sums);
                    each([=](Py_ssize_t row, std::uint32_t, const PathNode& node) { add(row, node); });
                });
            });
        }
        std::lock_guard<std::mutex> lock(mutex);
        buffers.push_back(std::move(dense));
    });
}

}  // namespace mlx_forest
#pragma GCC visibility pop
