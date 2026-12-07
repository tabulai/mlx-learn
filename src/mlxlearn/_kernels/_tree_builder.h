// Shared dense CART training and seeded split selection.
#pragma once
#include "_radius_common.h"
#include <deque>
#include <numeric>

#pragma GCC visibility push(hidden)
namespace mlx_tree {
using mlx_radius::Buffer;
using mlx_radius::DType;
using mlx_radius::InputError;
using mlx_radius::RawVector;
using mlx_radius::get_buffer;
using mlx_radius::parallel_for;
using mlx_radius::raise_exception;

using Index = std::int32_t;
constexpr float feature_tolerance = 1.e-7f;
constexpr double eps = std::numeric_limits<double>::epsilon();

struct Entry {
    float value;
    Index row;
};

// Serialized in native byte order. Keep aligned with the estimator's node dtype.
struct Node {
    Index left = -1, right = -1, feature = -2, samples;
    double threshold = -2., impurity;
};
static_assert(sizeof(Node) == 32 && offsetof(Node, threshold) == 16);

struct Split {
    double score = -std::numeric_limits<double>::infinity();
    int cut = 0;
    double left_gini = 0., right_gini = 0.;
};

inline double gini(std::int64_t sum_squares, double n) {
    return 1. - double(sum_squares) / (n * n);
}

// Moving a single observation of class k changes sum(count**2) by
// 2*count[k]+1. Each distinct threshold therefore costs O(1), irrespective
// of the number of classes. Score arithmetic follows the CART Gini proxy.
inline Split best_threshold(const Entry* entries, int size, const Index* y, int classes,
                     const Index* total, std::int64_t squares, int min_leaf) {
    Split best;
    std::array<Index, 32> local{};
    std::vector<Index> extra;
    if (classes > int(local.size())) extra.resize(classes);
    Index* left = extra.empty() ? local.data() : extra.data();
    std::int64_t left_sq = 0, right_sq = squares;
    for (int p = 1; p <= size - min_leaf; ++p) {
        const int k = y[entries[p - 1].row];
        const Index count = left[k]++;
        left_sq += 2LL * count + 1;
        right_sq -= 2LL * (total[k] - count) - 1;
        if (p < min_leaf || entries[p].value <= entries[p - 1].value + feature_tolerance)
            continue;
        const double l = gini(left_sq, p), r = gini(right_sq, size - p);
        // The arm64 scikit-learn wheels round the left product, then fuse the
        // right product and subtraction. This also resolves roundoff-only ties.
        const double score = std::fma(-double(size - p), r, -p * l);
        if (score > best.score) best = {score, p, l, r};
    }
    return best;
}

inline Split binary_best_threshold(const Entry* entries, int n, const Index* y, const Index* total,
                                   int min_leaf) {
    Split best;
    std::int64_t left0 = 0;
    // Binary Gini improvement is monotone in D²/(p*q), where D =
    // n*left0 - p*total0. This determinant fits in int64 for int32
    // row counts. D²/(p*q) <= n²; the margin covers conversion,
    // multiplication, division and roundoff in the canonical Gini score.
    double bound = -1.;
    const double error = 64. * eps * double(n) * double(n);
    for (int p = 1; p <= n - min_leaf; ++p) {
        left0 += (y[entries[p - 1].row] == 0);
        const int q = n - p;
        const double d = double(n * left0 - std::int64_t(p) * total[0]);
        const double square = d * d, denom = double(p) * q;
        if (square < bound * denom || p < min_leaf ||
            entries[p].value <= entries[p - 1].value + feature_tolerance)
            continue;
        const std::int64_t left1 = p - left0, right0 = total[0] - left0, right1 = total[1] - left1;
        const double li = gini(left0 * left0 + left1 * left1, p),
                     ri = gini(right0 * right0 + right1 * right1, q);
        const double score = std::fma(-double(q), ri, -p * li);
        if (score > best.score) {
            best = {score, p, li, ri};
            bound = square / denom - error;
        }
    }
    return best;
}

struct Task {
    int begin, size, depth, known_constants, parent;
    bool left_child;
    std::vector<Index> total;
    std::vector<Split> candidates;
    std::int64_t squares = 0;
    int plan_index = -1;

    void prepare(int features, int max_depth, int min_split, int min_leaf) {
        for (Index n : total) squares += std::int64_t(n) * n;
        if (depth < max_depth && size >= min_split && size / 2 >= min_leaf &&
            gini(squares, size) > eps)
            candidates.resize(features);
    }
};

inline double split_gain(const Task& task, const Split& split, int rows) {
    const int left = split.cut, right = task.size - left;
    return (double(task.size) / rows) * std::fma(-double(left) / task.size, split.left_gini,
        std::fma(-double(right) / task.size, split.right_gini, gini(task.squares, task.size)));
}

inline void route_children(const Entry* chosen, const Index* labels, unsigned char* goes_left,
                           Task& left, Task& right, int features, int max_depth, int min_split, int min_leaf) {
    for (int i = 0; i < left.size; ++i) {
        const Index row = chosen[i].row;
        goes_left[row] = 1;
        ++left.total[labels[row]];
    }
    for (int i = left.size; i < left.size + right.size; ++i) goes_left[chosen[i].row] = 0;
    for (std::size_t k = 0; k < right.total.size(); ++k) right.total[k] -= left.total[k];
    left.prepare(features, max_depth, min_split, min_leaf);
    right.prepare(features, max_depth, min_split, min_leaf);
}

// The root's scratch column is borrowed from the second partition bank.
template <class Load>
inline void sort_feature_values(int rows, Entry* column, Entry* scratch, Load load) {
    auto value_at = [&](int i) {
        const float v = load(i);
        if (!std::isfinite(v)) throw InputError("training features must be finite");
        return v;
    };
    if (rows < 1024) {
        for (int i = 0; i < rows; ++i) column[i] = {value_at(i), i};
        std::sort(column, column + rows, [](Entry a, Entry b) { return a.value < b.value; });
        return;
    }

    // Three stable radix passes. Fuse the digit histograms and finite check
    // into the strided input load. Flipping a positive sign bit and inverting
    // all bits of a negative float puts finite IEEE values in numerical order.
    auto key = [](float value) {
        const auto bits = mlx_radius::float_bits(value);
        return bits ^ ((bits >> 31) ? UINT32_MAX : 0x80000000u);
    };
    constexpr int bins = 1 << 11;
    std::array<std::array<int, bins>, 3> counts{};
    for (int i = 0; i < rows; ++i) {
        const float value = value_at(i);
        const auto k = key(value);
        ++counts[0][k & (bins - 1)];
        ++counts[1][(k >> 11) & (bins - 1)];
        ++counts[2][k >> 22];
        scratch[i] = {value, i};
    }
    Entry *in = scratch, *out = column;
    for (unsigned pass = 0; pass < 3; ++pass) {
        auto& hist = counts[pass];
        int prefix = 0;
        for (int& count : hist) {
            const int frequency = count;
            count = prefix;
            prefix += frequency;
        }
        const unsigned shift = pass * 11;
        for (int i = 0; i < rows; ++i) {
            const Entry e = in[i];
            const auto digit = (key(e.value) >> shift) & (bins - 1);
            out[hist[digit]++] = e;
        }
        std::swap(in, out);
    }
}

inline void sort_feature(const float* x, int stride, int rows, Entry* column, Entry* scratch) {
    sort_feature_values(rows, column, scratch, [&](int row) { return x[std::size_t(row) * stride]; });
}

// Authors: The scikit-learn developers
// SPDX-License-Identifier: BSD-3-Clause
// Adapted 2026-12-01 from sklearn/tree/_splitter.pyx and utils/_random.pxd
// to apply CART's seeded feature tie order after parallel candidate scoring.
inline int select_feature(const std::vector<Split>& candidates, int& known,
                          std::vector<int>& order, std::vector<int>& constants, unsigned& seed) {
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


// Accelerators may provide shared storage and produce split candidates for large
// nodes. The same builder keeps the seeded DFS, stopping rules and node layout.
struct PlannedNode {
    Task task;
    int children = -1;  // Index of the left child; its sibling follows immediately.
    double threshold = 0.;
};

class TrainingBackend {
public:
    virtual ~TrainingBackend() = default;
    virtual void prepare_root(Task& task, Entry*& sorted, Entry*& scratch) = 0;
    virtual void plan_descendants(Task&, std::deque<PlannedNode>&, int, int, double) = 0;
    virtual bool handles_children(int size, int active) const = 0;
    virtual void partition_and_score(Task& left, Task& right, Entry* target, int known,
                                     const std::vector<int>& order, const unsigned char* goes_left) = 0;
};

class Builder {
public:
    Builder(const float* x, const Index* y, int rows, int features, int classes,
            int max_depth, int min_split, int min_leaf, unsigned seed, double min_decrease,
            TrainingBackend* backend = nullptr)
        : x(x), labels(y, y + rows), rows(rows), features(features), classes(classes), max_depth(max_depth),
          min_split(min_split), min_leaf(min_leaf), seed(seed), min_decrease(min_decrease),
          order(features), constants(features), backend(backend),
          goes_left(rows), workers(std::max(1u, std::thread::hardware_concurrency())) {
        std::iota(order.begin(), order.end(), 0);
    }

    void run() {
        const std::size_t entries = std::size_t(rows) * features;
        if (entries > a.max_size()) throw std::bad_alloc();
        Task root{0, rows, 0, 0, -1, false, std::vector<Index>(classes)};
        for (Index k : labels) {
            if (k < 0 || k >= classes) throw InputError("invalid class index");
            ++root.total[k];
        }
        root.prepare(features, max_depth, min_split, min_leaf);
        if (root.candidates.empty()) {
            for (std::size_t i = 0; i < entries; ++i)
                if (!std::isfinite(x[i])) throw InputError("training features must be finite");
            append_node(root);
            return;
        }

        // Sort each feature just once. Each split stably partitions its
        // presorted columns into the other bank, preserving both child orders.
        Entry *first, *second;
        if (backend) {
            backend->prepare_root(root, first, second);
        } else {
            a.resize(entries);
            b.resize(entries);
            first = a.data();
            second = b.data();
            parallel_for(features, workers, double(entries) * 25., [&](std::size_t f) {
                Entry* column = a.data() + f * rows;
                sort_feature(x + f, features, rows, column, b.data() + f * rows);
                score_feature(root, int(f), column);
            });
        }

        std::deque<PlannedNode> plan;
        if (backend) backend->plan_descendants(root, plan, max_depth, min_split, min_decrease);
        std::vector<Task> stack;
        stack.push_back(std::move(root));
        while (!stack.empty()) {
            Task t = std::move(stack.back());
            stack.pop_back();
            const int node = append_node(t);
            if (t.candidates.empty()) continue;

            Entry* source = ((t.depth % 2) ? second : first) + std::size_t(t.begin) * features;
            Entry* target = ((t.depth % 2) ? first : second) + std::size_t(t.begin) * features;
            auto column = [&](int f) { return source + std::size_t(f) * t.size; };
            int known = t.known_constants;
            const int f = select_feature(t.candidates, known, order, constants, seed);
            if (f < 0) continue;
            if (t.plan_index >= 0 && plan[t.plan_index].children >= 0) {
                // The winning feature was unique at this node. Descendants
                // may have reused its bank, so recover its saved threshold.
                // select_feature above still consumes every seeded draw.
                const auto& prepared = plan[t.plan_index];
                nodes[node].threshold = prepared.threshold;
                nodes[node].feature = f;
                for (int side : {1, 0}) {
                    auto& child = plan[prepared.children + side].task;
                    child.parent = node;
                    child.known_constants = known;
                    stack.push_back(std::move(child));
                }
                continue;
            }
            const Split split = t.candidates[f];
            const int left = split.cut, right = t.size - left;
            if (split_gain(t, split, rows) + eps < min_decrease) continue;
            nodes[node].feature = f;
            nodes[node].threshold = (double(column(f)[left - 1].value) +
                                     double(column(f)[left].value)) * .5;

            Task l{t.begin, left, t.depth + 1, known, node, true, std::vector<Index>(classes)};
            Task r{t.begin + left, right, t.depth + 1, known, node, false, t.total};
            route_children(column(f), labels.data(), goes_left.data(), l, r, features,
                           max_depth, min_split, min_leaf);

            // Each feature worker partitions the parent and immediately scores
            // the two resulting sorted child columns while they are cache-hot.
            // Splits are selected later in the seeded depth-first order.
            if (!l.candidates.empty() || !r.candidates.empty()) {
                const int active = features - known;
                if (backend && backend->handles_children(t.size, active)) {
                    backend->partition_and_score(l, r, target, known, order, goes_left.data());
                } else {
                    // Amortize GCD submission on small nodes and give each worker
                    // contiguous child columns. At least ~8k entries per work item.
                    constexpr int entries_per_chunk = 8192;
                    const auto work = std::int64_t(t.size) * active;
                    const int chunks = int(std::clamp<std::int64_t>(work / entries_per_chunk, 1, active));
                    parallel_for(chunks, workers, double(work) * 5., [&](std::size_t chunk) {
                        const auto begin = chunk * active / chunks;
                        const auto end = (chunk + 1) * active / chunks;
                        for (auto j = begin; j < end; ++j) {
                            const int feature = order[known + j];
                            const Entry* in = column(feature);
                            Entry* out_left = target + std::size_t(feature) * left;
                            Entry* out_right = target + std::size_t(features) * left
                                                     + std::size_t(feature) * right;
                            int lp = 0, rp = 0;
                            for (int i = 0; i < t.size; ++i) {
                                const Entry e = in[i];
                                if (goes_left[e.row]) out_left[lp++] = e;
                                else out_right[rp++] = e;
                            }
                            if (!l.candidates.empty()) score_feature(l, feature, out_left);
                            if (!r.candidates.empty()) score_feature(r, feature, out_right);
                        }
                    });
                }
            }
            stack.push_back(std::move(r));
            stack.push_back(std::move(l));
        }
    }

    std::vector<Node> nodes;
    std::vector<Index> counts;
    int depth = 0;

private:
    int append_node(const Task& t) {
        if (nodes.size() >= std::size_t(INT32_MAX)) throw std::bad_alloc();
        const int node = int(nodes.size());
        if (t.parent >= 0)
            (t.left_child ? nodes[t.parent].left : nodes[t.parent].right) = node;
        depth = std::max(depth, t.depth);
        counts.insert(counts.end(), t.total.begin(), t.total.end());
        nodes.push_back({-1, -1, -2, t.size, -2., gini(t.squares, t.size)});
        return node;
    }

    void score_feature(Task& task, int feature, const Entry* entries) const {
        if (is_constant(entries, task.size)) {
            task.candidates[feature].cut = -1;
        } else if (backend && classes == 2) {
            task.candidates[feature] = binary_best_threshold(entries,task.size,labels.data(),task.total.data(),min_leaf);
        } else {
            task.candidates[feature] = best_threshold(entries, task.size, labels.data(),
                classes, task.total.data(), task.squares, min_leaf);
        }
    }

    static bool is_constant(const Entry* data, int size) {
        return data[size - 1].value <= data[0].value + feature_tolerance;
    }

    const float* x;
    const std::vector<Index> labels;
    int rows, features, classes, max_depth, min_split, min_leaf;
    unsigned seed;
    double min_decrease;
    std::vector<int> order, constants;
    TrainingBackend* backend;
    RawVector<Entry> a, b;
    RawVector<unsigned char> goes_left;
    int workers;
};

}  // namespace mlx_tree
#pragma GCC visibility pop
