// Hierarchical exact C-SVC optimization. This implementation is independent of
// external implementations; it uses the published working-set decomposition idea.
// Local arithmetic and the complete gradient stay in double precision.
#include "_smo_common.h"

#include <cstring>
#include <functional>
#include <iterator>
#include <list>
#include <numeric>
#include <unordered_map>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
using namespace smo;

// Exponent tests instead of std::isfinite with an early exit, so the scans vectorize.
bool all_finite(const float* values, Py_ssize_t count) {
    constexpr Py_ssize_t tile = 4096;
    constexpr std::uint32_t exponent = 0x7f800000u;
    for (Py_ssize_t start = 0; start < count; start += tile) {
        const Py_ssize_t stop = std::min(start + tile, count);
        std::uint32_t bad = 0;
        for (Py_ssize_t k = start; k < stop; ++k) {
            std::uint32_t bits;
            std::memcpy(&bits, values + k, sizeof bits);
            bad |= static_cast<std::uint32_t>((bits & exponent) == exponent);
        }
        if (bad) return false;
    }
    return true;
}
bool all_finite(const double* values, Py_ssize_t count) {
    constexpr std::uint64_t exponent = 0x7ff0000000000000u;
    std::uint64_t bad = 0;
    for (Py_ssize_t k = 0; k < count; ++k) {
        std::uint64_t bits;
        std::memcpy(&bits, values + k, sizeof bits);
        bad |= static_cast<std::uint64_t>((bits & exponent) == exponent);
    }
    return !bad;
}

// A pair's rows inside a Gram that may cover more samples: coordinates below
// `split` start at `first`, the others sit `gap` columns (and rows) further on.
struct Span { Py_ssize_t stride, first, split, gap; };
struct Row {
    const float *head, *tail;
    Py_ssize_t split;
    float operator[](Py_ssize_t k) const { return (k < split ? head : tail)[k]; }
};

// Owned kernel rows, least recently requested first. Only the current working
// set's missing rows need a temporary callback buffer.
class Rows {
    const float* gram_;
    PyObject* fetch_;
    Py_ssize_t n_, capacity_;
    AllowThreads& threads_;
    struct Entry {
        Py_ssize_t id;
        std::vector<float> values;
    };
    std::list<Entry> lru_;
    std::unordered_map<Py_ssize_t, std::list<Entry>::iterator> lookup_;
    Span span_;
public:
    Rows(const float* gram, PyObject* fetch, Py_ssize_t n, Py_ssize_t capacity, const Span& span, AllowThreads& threads)
        : gram_(gram), fetch_(fetch), n_(n), capacity_(capacity), threads_(threads), span_(span) {}
    Py_ssize_t split() const { return span_.split; }
    void prepare(const std::vector<Py_ssize_t>& requested) {
        if (gram_) return;
        if (requested.size() > static_cast<std::size_t>(capacity_))
            throw std::logic_error("working set exceeds row cache");
        std::vector<Py_ssize_t> missing;
        // Protect every hit before evicting anything: requested contains at
        // most capacity_ distinct IDs, so the oldest entries evicted below
        // cannot belong to this working set.
        for (auto id : requested) {
            auto hit = lookup_.find(id);
            if (hit == lookup_.end()) missing.push_back(id);
            else lru_.splice(lru_.end(), lru_, hit->second);
        }
        if (missing.empty()) return;
        std::vector<std::list<Entry>::iterator> destinations;
        for (auto id : missing) {
            if (static_cast<Py_ssize_t>(lru_.size()) == capacity_) {
                lookup_.erase(lru_.front().id);
                lru_.splice(lru_.end(), lru_, lru_.begin());
                lru_.back().id = id;
            } else {
                lru_.push_back({id, {}});
            }
            auto entry = std::prev(lru_.end());
            lookup_.emplace(id, entry);
            destinations.push_back(entry);
        }
        threads_.restore();
        {
            PyObject* list = PyList_New(static_cast<Py_ssize_t>(missing.size()));
            if (!list) throw PythonError{};
            for (Py_ssize_t i = 0; i < static_cast<Py_ssize_t>(missing.size()); ++i) {
                PyObject* item = PyLong_FromSsize_t(missing[i]);
                if (!item) { Py_DECREF(list); throw PythonError{}; }
                PyList_SET_ITEM(list, i, item);
            }
            PyObject* fetched = PyObject_CallFunctionObjArgs(fetch_, list, nullptr);
            Py_DECREF(list);
            if (!fetched) throw PythonError{};
            Buffer buffer;
            bool valid = get_buffer(fetched, buffer, false, "kernel rows", 'f', 2);
            Py_DECREF(fetched);
            if (!valid) throw PythonError{};
            if (buffer.view.shape[0] != static_cast<Py_ssize_t>(missing.size()) || buffer.view.shape[1] != n_) {
                PyErr_SetString(PyExc_ValueError, "kernel rows must have shape (len(indices), n_samples)");
                throw PythonError{};
            }
            const float* source = static_cast<const float*>(buffer.view.buf);
            for (auto entry : destinations) {
                entry->values.assign(source, source + n_);
                source += n_;
            }
        }
        threads_.release();
        for (auto entry : destinations)
            if (!all_finite(entry->values.data(), n_)) throw std::invalid_argument("kernel rows must be finite");
    }
    Row get(Py_ssize_t id) const {
        if (gram_) {
            const Py_ssize_t row = span_.first + id + (id < span_.split ? 0 : span_.gap);
            const float* head = gram_ + row * span_.stride + span_.first;
            return {head, head + span_.gap, span_.split};
        }
        auto hit = lookup_.find(id);
        if (hit == lookup_.end()) throw std::logic_error("unprepared kernel row");
        const float* values = hit->second->values.data();
        return {values, values, n_};
    }
};

bool up(double a, double c, double y) {
    // A fixed [0,0] coordinate has no feasible direction and contributes to
    // neither set; the estimator already removes these rows before solving.
    return c > 0 && (y > 0 ? a < c : a > 0);
}
bool low(double a, double c, double y) { return c > 0 && (y > 0 ? a > 0 : a < c); }
// Zero where a coordinate may still move up (or down), -inf where it is blocked,
// so one addition per coordinate applies the feasibility test. Only the entries
// of a changed working set are ever refreshed.
struct Directions {
    std::vector<double> up, low;
    explicit Directions(Py_ssize_t n) : up(static_cast<std::size_t>(n)), low(static_cast<std::size_t>(n)) {}
    void set(Py_ssize_t k, double a, double c, double y) {
        up[k] = ::up(a, c, y) ? 0.0 : -infinity;
        low[k] = ::low(a, c, y) ? 0.0 : -infinity;
    }
};
// Violation of one coordinate: -g over the up set, +g over the low set.
template <bool upper>
double violation(double flag, double gradient) { return upper ? flag - gradient : flag + gradient; }
template <bool upper>
double tile_max(const double* flag, const double* g, Py_ssize_t count) {
    // Independent lanes let the compiler vectorize without reassociation flags.
    constexpr Py_ssize_t lanes = 8;
    double top[lanes];
    std::fill(top, top + lanes, -infinity);
    Py_ssize_t k = 0;
    for (; k + lanes <= count; k += lanes)
        for (Py_ssize_t l = 0; l < lanes; ++l) {
            const double value = violation<upper>(flag[k + l], g[k + l]);
            top[l] = value > top[l] ? value : top[l];
        }
    double best = -infinity;
    for (; k < count; ++k) best = std::max(best, violation<upper>(flag[k], g[k]));
    for (double value : top) best = std::max(best, value);
    return best;
}
constexpr Py_ssize_t scan_tile = 128;
struct Best { double value = -infinity; Py_ssize_t id = -1; };
// Largest violation; ties go to the largest index.
template <bool upper>
Best last_max(const double* flag, const double* g, Py_ssize_t n) {
    Best best;
    Py_ssize_t from = 0, to = 0;
    for (Py_ssize_t start = 0; start < n; start += scan_tile) {
        const Py_ssize_t stop = std::min(start + scan_tile, n);
        const double top = tile_max<upper>(flag + start, g + start, stop - start);
        if (top > -infinity && top >= best.value) { best.value = top; from = start; to = stop; }
    }
    for (Py_ssize_t k = to; k-- > from;)
        if (violation<upper>(flag[k], g[k]) == best.value) { best.id = k; break; }
    return best;
}
struct Extremes {
    double high = -infinity, bottom = -infinity;
    Py_ssize_t i = -1, j = -1;
    double gap() const { return i < 0 || j < 0 ? 0 : high + bottom; }
};
Extremes extremes(const Directions& move, const std::vector<double>& g) {
    const Py_ssize_t n = static_cast<Py_ssize_t>(g.size());
    const Best a = last_max<true>(move.up.data(), g.data(), n), b = last_max<false>(move.low.data(), g.data(), n);
    return {a.value, b.value, a.id, b.id};
}

// Analytic minimization of the two-variable feasible segment. Explicit box
// branches preserve equality and exact bound values, including unequal C_i/C_j.
bool pair_step(double& ai, double& aj, double ci, double cj, double yi, double yj,
               double gi, double gj, double quadratic, double tau) {
    if (quadratic <= 0) quadratic = tau;
    const double old_i = ai, old_j = aj;
    const double gradient_i = yi * gi, gradient_j = yj * gj;
    if (yi != yj) {
        const double delta = (-gradient_i - gradient_j) / quadratic;
        const double difference = old_i - old_j;
        ai = old_i + delta; aj = old_j + delta;
        if (difference > 0) {
            if (aj < 0) { aj = 0; ai = difference; }
        } else if (ai < 0) { ai = 0; aj = -difference; }
        if (difference > ci - cj) {
            if (ai > ci) { ai = ci; aj = ci - difference; }
        } else if (aj > cj) { aj = cj; ai = cj + difference; }
    } else {
        const double delta = (gradient_i - gradient_j) / quadratic;
        const double total = old_i + old_j;
        ai = old_i - delta; aj = old_j + delta;
        if (total > ci) {
            if (ai > ci) { ai = ci; aj = total - ci; }
        } else if (aj < 0) { aj = 0; ai = total; }
        if (total > cj) {
            if (aj > cj) { aj = cj; ai = total - cj; }
        } else if (ai < 0) { ai = 0; aj = total; }
    }
    // Without a bound a step can overflow. The caller judges the sum of all coefficients.
    return std::isfinite(ai) && std::isfinite(aj) && (ai != old_i || aj != old_j);
}

// The `wanted` largest violations, best first, ties to the larger index. Each
// group maximum is itself a candidate, so the wanted-th largest maximum bounds
// the answer from below and only groups reaching it are read element by element.
template <bool upper>
void top_violations(const double* flag, const double* g, Py_ssize_t n, std::size_t wanted,
                    std::vector<double>& maxima, std::vector<double>& ranked, std::vector<Best>& kept) {
    constexpr Py_ssize_t group = 16;
    maxima.clear();
    for (Py_ssize_t start = 0; start < n; start += group)
        maxima.push_back(tile_max<upper>(flag + start, g + start, std::min(group, n - start)));
    double threshold = -infinity;
    if (wanted && maxima.size() > wanted) {
        ranked = maxima;
        std::nth_element(ranked.begin(), ranked.begin() + (wanted - 1), ranked.end(), std::greater<double>());
        threshold = ranked[wanted - 1];
    }
    kept.clear();
    for (std::size_t at = 0; at < maxima.size(); ++at) {
        if (maxima[at] == -infinity || maxima[at] < threshold) continue;
        const Py_ssize_t start = static_cast<Py_ssize_t>(at) * group, stop = std::min(start + group, n);
        for (Py_ssize_t k = start; k < stop; ++k) {
            const double value = violation<upper>(flag[k], g[k]);
            if (value > -infinity && value >= threshold) kept.push_back({value, k});
        }
    }
    const auto count = std::min(wanted, kept.size());
    std::partial_sort(kept.begin(), kept.begin() + count, kept.end(), [](const Best& a, const Best& b) {
        return a.value != b.value ? a.value > b.value : a.id > b.id;
    });
    kept.resize(count);
}

// Places in a wide working set that go to new violators; narrow sets give half.
constexpr Py_ssize_t fresh_places = 32;
struct Chooser {
    struct Kept { double change; Py_ssize_t id; bool free; };
    std::vector<Kept> retain;
    std::vector<Best> upper, lower;
    std::vector<double> maxima, ranked;
    std::vector<unsigned char> selected;
    explicit Chooser(Py_ssize_t n) : selected(static_cast<std::size_t>(n), 0) {}

    std::vector<Py_ssize_t> operator()(const double* alpha, const double* C, const double* y,
                                       Directions& move, const std::vector<double>& g, const Extremes& e,
                                       Py_ssize_t width, const std::vector<Py_ssize_t>& previous,
                                       const std::vector<double>& previous_delta) {
        std::vector<Py_ssize_t> result;
        result.reserve(static_cast<std::size_t>(width));
        auto add = [&](Py_ssize_t id) {
            if (id >= 0 && !selected[id] && result.size() < static_cast<std::size_t>(width)) {
                selected[id] = 1; result.push_back(id);
            }
        };
        // Always include BOTH global extrema. A local solve alone is not a global
        // stopping test; these inclusions guarantee a genuinely violating pair.
        add(e.i); add(e.j);
        retain.clear();
        for (std::size_t k = 0; k < previous.size(); ++k) {
            const auto id = previous[k];
            retain.push_back({std::abs(previous_delta[k]), id, alpha[id] > 0 && alpha[id] < C[id]});
        }
        std::sort(retain.begin(), retain.end(), [](const Kept& a, const Kept& b) {
            return a.free != b.free ? a.free : a.change != b.change ? a.change > b.change : a.id > b.id;
        });
        for (const auto& kept : retain) {
            if (result.size() >= static_cast<std::size_t>(std::max(Py_ssize_t{2}, width - std::min(width / 2, fresh_places)))) break;
            if (C[kept.id] > 0) add(kept.id);
        }
        // Each list alone holds distinct unselected coordinates, so no more of them
        // than open places are ever read.
        const std::size_t open = static_cast<std::size_t>(width) - result.size(), fixed = result.size();
        for (auto id : result) move.up[id] = move.low[id] = -infinity;
        const Py_ssize_t n = static_cast<Py_ssize_t>(g.size());
        top_violations<true>(move.up.data(), g.data(), n, open, maxima, ranked, upper);
        top_violations<false>(move.low.data(), g.data(), n, open, maxima, ranked, lower);
        for (std::size_t k = 0; k < fixed; ++k) { auto id = result[k]; move.set(id, alpha[id], C[id], y[id]); }
        for (std::size_t k = 0; (k < upper.size() || k < lower.size()) && result.size() < static_cast<std::size_t>(width); ++k) {
            if (k < upper.size()) add(upper[k].id);
            if (k < lower.size()) add(lower[k].id);
        }
        for (auto id : result) selected[id] = 0;
        return result;
    }
};

// The samples behind a linear kernel, in two blocks. Two passes over them give the gradient
// that rounded kernel entries only approximate: with large coefficients the rounding, and not
// the data, would decide where the solver stops.
struct Points {
    const double *head = nullptr, *tail = nullptr;
    Py_ssize_t split = 0, features = 0;
    explicit operator bool() const { return head; }
    const double* row(Py_ssize_t k) const { return k < split ? head + k * features : tail + (k - split) * features; }
    double product(const double* a, const double* b) const {
        constexpr Py_ssize_t lanes = 8;
        double sums[lanes] = {}, total = 0;
        Py_ssize_t j = 0;
        for (; j + lanes <= features; j += lanes)
            for (Py_ssize_t l = 0; l < lanes; ++l) sums[l] += a[j + l] * b[j + l];
        for (; j < features; ++j) total += a[j] * b[j];
        for (double sum : sums) total += sum;
        return total;
    }
    // The sum of coefficient(i) * x_id(i)
    template <class Id, class Coefficient>
    std::vector<double> combine(Py_ssize_t count, Id id, Coefficient coefficient) const {
        std::vector<double> primal(static_cast<std::size_t>(features));
        for (Py_ssize_t i = 0; i < count; ++i) {
            const double scale = coefficient(i), *x = row(id(i));
            if (scale != 0) for (Py_ssize_t j = 0; j < features; ++j) primal[j] += scale * x[j];
        }
        return primal;
    }
    // gradient[k] += x_k . sum of coefficient(i) * x_id(i)
    template <class Id, class Coefficient>
    void add(std::vector<double>& g, Py_ssize_t count, Id id, Coefficient coefficient) const {
        const std::vector<double> primal = combine(count, id, coefficient);
        for (std::size_t k = 0; k < g.size(); ++k) g[k] += product(primal.data(), row(static_cast<Py_ssize_t>(k)));
    }
};

// gradient[from:to] += sum of coefficients * rows. One gradient tile stays hot
// for the whole batch and four rows are added per pass, in order, so every sum
// rounds exactly as adding one row at a time would.
void add_span(double* gradient, Py_ssize_t from, Py_ssize_t to, const std::vector<const float*>& rows,
              const std::vector<double>& scale) {
    constexpr Py_ssize_t tile = 1024;
    for (Py_ssize_t start = from; start < to; start += tile) {
        double* values = gradient + start;
        const auto count = std::min(tile, to - start);
        std::size_t k = 0;
        for (; k + 4 <= rows.size(); k += 4) {
            const float *r0 = rows[k] + start, *r1 = rows[k + 1] + start,
                        *r2 = rows[k + 2] + start, *r3 = rows[k + 3] + start;
            const double s0 = scale[k], s1 = scale[k + 1], s2 = scale[k + 2], s3 = scale[k + 3];
            for (Py_ssize_t t = 0; t < count; ++t) {
                double value = values[t];
                value += s0 * static_cast<double>(r0[t]);
                value += s1 * static_cast<double>(r1[t]);
                value += s2 * static_cast<double>(r2[t]);
                value += s3 * static_cast<double>(r3[t]);
                values[t] = value;
            }
        }
        for (; k < rows.size(); ++k) {
            const float* row = rows[k] + start;
            for (Py_ssize_t t = 0; t < count; ++t) values[t] += scale[k] * static_cast<double>(row[t]);
        }
        if (!all_finite(values, count)) throw std::invalid_argument("nonfinite SMO gradient");
    }
}

void add_rows(std::vector<double>& gradient, Rows& rows,
              const std::vector<Py_ssize_t>& ids, const std::vector<double>& coefficients) {
    const Py_ssize_t n = static_cast<Py_ssize_t>(gradient.size()), split = std::min(rows.split(), n);
    std::vector<const float*> heads, tails;
    std::vector<double> scale;
    for (std::size_t k = 0; k < ids.size(); ++k) {
        if (coefficients[k] == 0) continue;
        const Row row = rows.get(ids[k]);
        heads.push_back(row.head); tails.push_back(row.tail); scale.push_back(coefficients[k]);
    }
    add_span(gradient.data(), 0, split, heads, scale);
    if (split < n) add_span(gradient.data(), split, n, tails, scale);
}

void reconstruct(std::vector<double>& g, const double* alpha, const double* y,
                 Rows& rows, Py_ssize_t width) {
    for (Py_ssize_t k = 0; k < static_cast<Py_ssize_t>(g.size()); ++k) g[k] = -y[k];
    std::vector<Py_ssize_t> ids;
    std::vector<double> weights;
    for (Py_ssize_t k = 0; k < static_cast<Py_ssize_t>(g.size()); ++k) {
        if (alpha[k] == 0) continue;
        ids.push_back(k); weights.push_back(alpha[k] * y[k]);
        if (ids.size() == static_cast<std::size_t>(width)) {
            rows.prepare(ids); add_rows(g, rows, ids, weights); ids.clear(); weights.clear();
        }
    }
    if (!ids.empty()) { rows.prepare(ids); add_rows(g, rows, ids, weights); }
}

// Working-set subproblem in contiguous doubles, padded with blocked coordinates.
struct Local {
    std::vector<double> kernel, alpha, g, C, y, diag, gains;
    Directions move{0};
    void resize(Py_ssize_t p) {
        kernel.assign(static_cast<std::size_t>(p) * p, 0.0);
        for (auto* values : {&alpha, &g, &C, &y, &diag, &gains}) values->assign(static_cast<std::size_t>(p), 0.0);
        for (auto* flags : {&move.up, &move.low}) flags->assign(static_cast<std::size_t>(p), -infinity);
    }
};
#if defined(__aarch64__)
// (value, index) maxima over 8 lanes; >= keeps the last index of a tie inside a
// lane and the reduction keeps the largest index across lanes.
struct LaneBest {
    float64x2_t value[4]; uint64x2_t index[4];
    explicit LaneBest(double start) {
        for (int v = 0; v < 4; ++v) { value[v] = vdupq_n_f64(start); index[v] = vdupq_n_u64(0); }
    }
    Best reduce(double start) const {
        double values[8]; std::uint64_t ids[8];
        for (int v = 0; v < 4; ++v) { vst1q_f64(values + 2 * v, value[v]); vst1q_u64(ids + 2 * v, index[v]); }
        Best best{start, -1};
        for (int l = 0; l < 8; ++l)
            if (values[l] != start && (best.id < 0 || values[l] > best.value ||
                (values[l] == best.value && static_cast<Py_ssize_t>(ids[l]) > best.id)))
                best = {values[l], static_cast<Py_ssize_t>(ids[l])};
        return best;
    }
};
Best local_first(const double* up, const double* g, Py_ssize_t p) {
    LaneBest best(-infinity);
    const std::uint64_t seed[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint64x2_t at[4];
    for (int v = 0; v < 4; ++v) at[v] = vld1q_u64(seed + 2 * v);
    const uint64x2_t step = vdupq_n_u64(8);
    for (Py_ssize_t k = 0; k < p; k += 8)
        for (int v = 0; v < 4; ++v) {
            const auto value = vsubq_f64(vld1q_f64(up + k + 2 * v), vld1q_f64(g + k + 2 * v));
            const auto take = vcgeq_f64(value, best.value[v]);
            best.value[v] = vbslq_f64(take, value, best.value[v]);
            best.index[v] = vbslq_u64(take, at[v], best.index[v]);
            at[v] = vaddq_u64(at[v], step);
        }
    return best.reduce(-infinity);
}
double local_bottom(const double* low, const double* g, Py_ssize_t p) {
    float64x2_t best[4];
    for (auto& b : best) b = vdupq_n_f64(-infinity);
    for (Py_ssize_t k = 0; k < p; k += 8)
        for (int v = 0; v < 4; ++v)
            best[v] = vmaxq_f64(best[v], vaddq_f64(vld1q_f64(low + k + 2 * v), vld1q_f64(g + k + 2 * v)));
    return vmaxvq_f64(vmaxq_f64(vmaxq_f64(best[0], best[1]), vmaxq_f64(best[2], best[3])));
}
// gain = difference^2 / q is maximized, which orders candidates exactly as
// minimizing its negation does.
Py_ssize_t local_second(const Local& local, Py_ssize_t i, double high, Py_ssize_t p, double tau) {
    const double *g = local.g.data(), *low = local.move.low.data(), *diag = local.diag.data(), *row = local.kernel.data() + i * p;
    LaneBest best(-1.0);
    const std::uint64_t seed[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint64x2_t at[4];
    for (int v = 0; v < 4; ++v) at[v] = vld1q_u64(seed + 2 * v);
    const uint64x2_t step = vdupq_n_u64(8);
    const auto top = vdupq_n_f64(high), di = vdupq_n_f64(diag[i]), floor = vdupq_n_f64(tau), zero = vdupq_n_f64(0.0), none = vdupq_n_f64(-1.0);
    for (Py_ssize_t k = 0; k < p; k += 8)
        for (int v = 0; v < 4; ++v) {
            const Py_ssize_t o = k + 2 * v;
            const auto difference = vaddq_f64(top, vaddq_f64(vld1q_f64(low + o), vld1q_f64(g + o)));
            const auto kernel = vld1q_f64(row + o);
            const auto curvature = vsubq_f64(vaddq_f64(di, vld1q_f64(diag + o)), vaddq_f64(kernel, kernel));
            const auto q = vbslq_f64(vcleq_f64(curvature, zero), floor, curvature);
            const auto gain = vbslq_f64(vcgtq_f64(difference, zero), vdivq_f64(vmulq_f64(difference, difference), q), none);
            const auto take = vcgeq_f64(gain, best.value[v]);
            best.value[v] = vbslq_f64(take, gain, best.value[v]);
            best.index[v] = vbslq_u64(take, at[v], best.index[v]);
            at[v] = vaddq_u64(at[v], step);
        }
    return best.reduce(-1.0).id;
}
#else
Best local_first(const double* up, const double* g, Py_ssize_t p) { return last_max<true>(up, g, p); }
double local_bottom(const double* low, const double* g, Py_ssize_t p) { return tile_max<false>(low, g, p); }
// Second-order partner of i: the most negative gain, ties to the larger index.
Py_ssize_t local_second(Local& local, Py_ssize_t i, double high, Py_ssize_t p, double tau) {
    constexpr Py_ssize_t lanes = 8;
    const double *g = local.g.data(), *low = local.move.low.data(), *diag = local.diag.data(),
                 *row = local.kernel.data() + i * p;
    const double diagonal = diag[i];
    double* gains = local.gains.data();
    double best[lanes];
    std::fill(best, best + lanes, infinity);
    for (Py_ssize_t k = 0; k < p; k += lanes)
        for (Py_ssize_t l = 0; l < lanes; ++l) {
            const double difference = high + (low[k + l] + g[k + l]);
            const double curvature = diagonal + diag[k + l] - 2.0 * row[k + l];
            const double q = curvature <= 0 ? tau : curvature;
            const double gain = -(difference * difference) / q;
            const double usable = difference > 0 ? gain : infinity;
            gains[k + l] = usable;
            best[l] = usable < best[l] ? usable : best[l];
        }
    double least = infinity;
    for (double value : best) least = std::min(least, value);
    if (least == infinity) return -1;
    for (Py_ssize_t k = p; k-- > 0;) if (gains[k] == least) return k;
    return -1;
}
#endif

// Inner products of a and of b with c, in lanes the compiler can vectorize.
void products(const double* a, const double* b, const double* c, Py_ssize_t n, double& ac, double& bc) {
    constexpr Py_ssize_t lanes = 8;
    double left[lanes] = {}, right[lanes] = {};
    Py_ssize_t k = 0;
    for (; k + lanes <= n; k += lanes)
        for (Py_ssize_t l = 0; l < lanes; ++l) { left[l] += a[k + l] * c[k + l]; right[l] += b[k + l] * c[k + l]; }
    ac = bc = 0;
    for (; k < n; ++k) { ac += a[k] * c[k]; bc += b[k] * c[k]; }
    for (Py_ssize_t l = 0; l < lanes; ++l) { ac += left[l]; bc += right[l]; }
}
// Row-major lower Cholesky factor with reciprocal diagonal; false unless every
// pivot exceeds `floor`. Two rows at a time share the loads of the rows above.
bool factorize(double* L, Py_ssize_t n, double floor) {
    for (Py_ssize_t i = 0; i < n; i += 2) {
        const bool two = i + 1 < n;
        double *a = L + i * n, *b = two ? a + n : a, s, t;
        for (Py_ssize_t k = 0; k < i; ++k) {
            const double* above = L + k * n;
            products(a, b, above, k, s, t);
            a[k] = (a[k] - s) * above[k];
            if (two) b[k] = (b[k] - t) * above[k];
        }
        products(a, b, a, i, s, t);
        const double first = a[i] - s;
        if (!(first > floor)) return false;
        a[i] = 1 / std::sqrt(first);
        if (!two) break;
        b[i] = (b[i] - t) * a[i];
        products(b, b, b, i + 1, s, t);
        const double second = b[i + 1] - s;
        if (!(second > floor)) return false;
        b[i + 1] = 1 / std::sqrt(second);
    }
    return true;
}

// Exact minimization over the free coordinates of a working set, up to the first
// bound on the way. Pair steps crawl when the kernel block of the free
// coordinates is ill conditioned, as with unscaled columns or a large C.
class FreeStep {
    std::vector<Py_ssize_t> free_;
    std::vector<double> factor_, step_;
public:
    enum Outcome { none, clipped, full };
    Outcome operator()(Local& local, Py_ssize_t p, double least) {
        free_.clear();
        for (Py_ssize_t k = 0; k < p; ++k)
            if (local.move.up[k] == 0 && local.move.low[k] == 0) free_.push_back(k);
        if (free_.size() < 3) return none;
        // The last free coordinate r absorbs the equality constraint, which leaves
        // the kernel of the differences to r.
        const Py_ssize_t n = static_cast<Py_ssize_t>(free_.size()) - 1, r = free_[n];
        const double *kernel = local.kernel.data(), *last = kernel + r * p;
        double largest = 0;
        for (Py_ssize_t i = 0; i < n; ++i) {
            const Py_ssize_t k = free_[i];
            largest = std::max(largest, kernel[k * p + k] - 2 * last[k] + last[r]);
        }
        // A ridge above the rounding of the entries keeps a singular block solvable and
        // only shortens the step.
        factor_.resize(static_cast<std::size_t>(n) * n);
        bool solvable = false;
        for (double ridge = least * largest; !solvable && ridge > 0 && ridge < 1e-4 * largest; ridge *= 100) {
            for (Py_ssize_t i = 0; i < n; ++i) {
                const double *row = kernel + free_[i] * p, shift = last[r] - row[r];
                double* out = factor_.data() + i * n;
                for (Py_ssize_t j = 0; j <= i; ++j) out[j] = (row[free_[j]] - last[free_[j]]) + shift;
                out[i] += ridge;
            }
            solvable = factorize(factor_.data(), n, 0.5 * ridge);
        }
        if (!solvable) return none;
        step_.assign(static_cast<std::size_t>(n) + 1, 0.0);
        for (Py_ssize_t i = 0; i < n; ++i) {
            const double* row = factor_.data() + i * n;
            double value = local.g[r] - local.g[free_[i]];
            for (Py_ssize_t j = 0; j < i; ++j) value -= row[j] * step_[j];
            step_[i] = value * row[i];
        }
        for (Py_ssize_t i = n; i-- > 0;) {
            const double* row = factor_.data() + i * n;
            step_[i] *= row[i];
            for (Py_ssize_t j = 0; j < i; ++j) step_[j] -= row[j] * step_[i];
            step_[n] -= step_[i];
        }
        double reach = 1;
        Py_ssize_t blocking = -1;
        for (Py_ssize_t i = 0; i <= n; ++i) {
            const Py_ssize_t k = free_[i];
            const double change = step_[i] * local.y[k];
            if (!std::isfinite(change)) return none;
            const double room = change > 0 ? (local.C[k] - local.alpha[k]) / change
                              : change < 0 ? local.alpha[k] / -change : infinity;
            if (room < reach) { reach = room; blocking = i; }
        }
        for (Py_ssize_t i = 0; i <= n; ++i) {
            const Py_ssize_t k = free_[i];
            const double old = local.alpha[k], change = step_[i] * local.y[k];
            const double value = i == blocking ? (change > 0 ? local.C[k] : 0.0)
                                               : std::min(std::max(old + reach * change, 0.0), local.C[k]);
            local.alpha[k] = value;
            local.move.set(k, value, local.C[k], local.y[k]);
            const double delta = (value - old) * local.y[k], *row = kernel + k * p;
            for (Py_ssize_t j = 0; j < p; ++j) local.g[j] += delta * row[j];
        }
        return blocking < 0 ? full : clipped;
    }
};
// Pair steps in one working set before the first free step and between later ones,
// and how many bounds one of them may run into.
constexpr Py_ssize_t pairs_before_free_step = 256, pairs_between_free_steps = 64, free_step_bounds = 16;
// Rounds after which a problem of known small rank gets its wider working set.
constexpr Py_ssize_t rounds_before_widening = 256;

Result optimize(const double* y, const double* C, const double* diag, double* alpha,
                Py_ssize_t n, const float* gram, PyObject* fetch, const Points& points, double tol,
                Py_ssize_t budget, Py_ssize_t width, Py_ssize_t wide, double tau, Py_ssize_t retained_rows, const Span& span, bool checked, AllowThreads& threads) {
    bool positive = false, negative = false;
    for (Py_ssize_t k = 0; k < n; ++k) {
        // An infinite bound is a hard margin: every box test against it is false.
        if ((y[k] != 1 && y[k] != -1) || !(C[k] >= 0) || !std::isfinite(diag[k]))
            throw std::invalid_argument("labels must be +/-1, bounds nonnegative, diagonal finite");
        if (!(alpha[k] >= 0 && alpha[k] <= C[k])) throw std::invalid_argument("the start must lie within the bounds");
        positive |= y[k] > 0 && C[k] > 0; negative |= y[k] < 0 && C[k] > 0;
    }
    if (!positive || !negative) throw std::invalid_argument("both labels must have a positive bound");
    if (gram && !checked && !all_finite(gram, n * n)) throw std::invalid_argument("Gram matrix must be finite");
    std::vector<double> g(static_cast<std::size_t>(n));
    Rows rows(gram, fetch, n, retained_rows, span, threads);
    Directions move(n);
    bool started = false;
    for (Py_ssize_t k = 0; k < n; ++k) { g[k] = -y[k]; started |= alpha[k] != 0; move.set(k, alpha[k], C[k], y[k]); }
    const auto refresh = [&] {
        if (!points) return reconstruct(g, alpha, y, rows, width);
        for (Py_ssize_t k = 0; k < n; ++k) g[k] = -y[k];
        points.add(g, n, [](Py_ssize_t k) { return k; }, [&](Py_ssize_t k) { return alpha[k] * y[k]; });
    };
    // Rounded entries move a margin by up to `rounding` times the sum of alpha. They may also describe a kernel
    // that is not positive semidefinite, whose dual problem has no bound, or lead pair steps in circles.
    const double rounding = 0x1p-24 * *std::max_element(diag, diag + n);
    const Py_ssize_t patience = std::max(budget / 4, Py_ssize_t{1} << 18);
    const bool hard = std::any_of(C, C + n, [](double bound) { return bound == infinity; });
    double total = std::accumulate(alpha, alpha + n, 0.0);
    // The same sum weighted by the diagonal: a far row counts only as far as it is used.
    double load = 0;
    if ((points || hard) && !(rounding * total <= 256)) {  // start again
        std::fill(alpha, alpha + n, 0.0);
        for (Py_ssize_t k = 0; k < n; ++k) move.set(k, 0, C[k], y[k]);
        total = 0;
        started = false;
    }
    for (Py_ssize_t k = 0; k < n; ++k) load += alpha[k] * diag[k];
    if (started) refresh();
    // No plane has a larger margin than |w| / sum(alpha), half the distance of two points of the convex hulls. It
    // shows that the classes touch long before the coefficients of the exact problem are large.
    const auto touching = [&] {
        const auto w = points.combine(n, [](Py_ssize_t k) { return k; }, [&](Py_ssize_t k) { return alpha[k] * y[k]; });
        return points.product(w.data(), w.data()) < 0x1p-66 * total * load;
    };
    Chooser choose_set(n);
    Local local;
    FreeStep free_step;
    std::vector<Py_ssize_t> previous;
    std::vector<double> previous_delta;
    Py_ssize_t iterations = 0, outer_steps = 0, improved = 0;
    double closest = infinity;
    // The rounded entries of a linear kernel serve until they no longer lead to the solution.
    bool converged = false, force_full_pair = false, reconstructed = started, exact = false;
    Certificate certify(tol, diag, n);
    while (iterations < budget) {
        const Extremes global = extremes(move, g);
        if (global.gap() < 0.9 * closest) { closest = global.gap(); improved = iterations; }
        if (global.gap() < tol) {
            // Only a gradient recomputed from alpha certifies convergence.
            // No subset residual or stalled-progress heuristic can return success.
            if (!reconstructed) refresh();
            reconstructed = true;
            const auto verdict = certify(extremes(move, g).gap(), alpha, n);
            if (verdict != Certificate::retry) { converged = verdict == Certificate::accept; break; }
            previous.clear(); previous_delta.clear();
            force_full_pair = true;
            exact = static_cast<bool>(points);
            continue;
        }
        std::vector<Py_ssize_t> ws;
        if (force_full_pair) {
            // Deterministic full second-order selection repairs a stalled local
            // solve, without resetting alpha or weakening the accuracy target.
            rows.prepare({global.i});
            const Row row_i = rows.get(global.i);
            double best = infinity;
            Py_ssize_t j = -1;
            for (Py_ssize_t k = 0; k < n; ++k) {
                if (!low(alpha[k], C[k], y[k])) continue;
                const double difference = global.high + g[k];
                if (difference <= 0) continue;
                double q = diag[global.i] + diag[k] - 2.0 * static_cast<double>(row_i[k]);
                if (q <= 0) q = tau;
                double gain = -(difference * difference) / q;
                if (gain <= best) { best = gain; j = k; }
            }
            if (j < 0) break;
            ws = {global.i, j};
        } else {
            ws = choose_set(alpha, C, y, move, g, global, width, previous, previous_delta);
        }
        if (!exact) rows.prepare(ws);
        const Py_ssize_t m = static_cast<Py_ssize_t>(ws.size());
        // Blocked coordinates pad the local problem to whole vector lanes.
        constexpr Py_ssize_t lanes = 8;
        const Py_ssize_t p = (m + lanes - 1) / lanes * lanes;
        local.resize(p);
        std::vector<double>&local_alpha = local.alpha, &local_g = local.g, &local_C = local.C, &local_y = local.y, &local_diag = local.diag;
        for (Py_ssize_t i = 0; i < m; ++i) {
            auto id = ws[i]; local_alpha[i] = alpha[id]; local_g[i] = g[id];
            local_C[i] = C[id]; local_y[i] = y[id]; local_diag[i] = diag[id];
            local.move.set(i, alpha[id], C[id], y[id]);
            if (exact) {
                for (Py_ssize_t j = 0; j <= i; ++j)
                    local.kernel[i * p + j] = local.kernel[j * p + i] = points.product(points.row(id), points.row(ws[j]));
                local_diag[i] = local.kernel[i * p + i];
                continue;
            }
            const Row row = rows.get(id);
            for (Py_ssize_t j = 0; j < m; ++j) local.kernel[i * p + j] = static_cast<double>(row[ws[j]]);
        }
        const double inner_tol = force_full_pair ? 0.0 : std::max(tol, global.gap() * 0.1);
        const Py_ssize_t inner_budget = force_full_pair ? 1 : std::min(budget - iterations, std::max(Py_ssize_t{100}, m * 100));
        Py_ssize_t next_free_step = pairs_before_free_step;
        const Py_ssize_t before = iterations;
        bool unbounded = false;
        for (Py_ssize_t inner = 0; inner < inner_budget && iterations < budget; ++inner) {
            if (inner == next_free_step) {
                auto outcome = FreeStep::clipped;
                for (Py_ssize_t k = 0; outcome == FreeStep::clipped && k < free_step_bounds && iterations < budget; ++k, ++iterations)
                    outcome = free_step(local, p, exact ? 1e-14 : 1e-9);
                next_free_step += (outcome == FreeStep::none ? 8 : 1) * pairs_between_free_steps;
                if (iterations == budget) break;
            }
            const Best first = local_first(local.move.up.data(), local_g.data(), p);
            const double bottom = local_bottom(local.move.low.data(), local_g.data(), p);
            const auto i = first.id;
            if ((i < 0 || bottom == -infinity ? 0 : first.value + bottom) < inner_tol) break;
            if (i < 0) break;
            const Py_ssize_t j = local_second(local, i, first.value, p, tau);
            if (j < 0) break;
            const double* row_i = local.kernel.data() + i * p, *row_j = local.kernel.data() + j * p;
            const double old_i = local_alpha[i], old_j = local_alpha[j];
            const double q = local_diag[i] + local_diag[j] - 2.0 * row_i[j];
            // Rows of both classes in one place: without upper bounds nothing ends this step.
            unbounded = q <= 0 && local_y[i] != local_y[j] && local_C[i] == infinity && local_C[j] == infinity;
            if (unbounded) break;
            bool changed = pair_step(local_alpha[i], local_alpha[j], local_C[i], local_C[j], local_y[i], local_y[j],
                                     local_g[i], local_g[j], q, tau);
            ++iterations;
            if (!changed) break;
            local.move.set(i, local_alpha[i], local_C[i], local_y[i]);
            local.move.set(j, local_alpha[j], local_C[j], local_y[j]);
            const double di = (local_alpha[i] - old_i) * local_y[i], dj = (local_alpha[j] - old_j) * local_y[j];
            double* values = local_g.data();
            for (Py_ssize_t k = 0; k < p; ++k) values[k] = (values[k] + di * row_i[k]) + dj * row_j[k];
        }
        double sum = unbounded ? infinity : total, weighted = unbounded ? infinity : load;
        for (Py_ssize_t k = 0; k < m; ++k) {
            const double change = local_alpha[k] - alpha[ws[k]];
            sum += change;
            weighted += change * diag[ws[k]];
        }
        if (points && !exact && !(rounding * sum <= (iterations - improved < patience ? 256 : 0x1p-6))) {
            // Drop this step and go on with the float64 samples.
            exact = reconstructed = true;
            iterations = before;
            refresh();
            previous.clear(); previous_delta.clear();
            continue;
        }
        if (hard && !(0x1p-24 * weighted <= (exact ? 0x1p36 : 1024)))
            throw std::invalid_argument("no hyperplane separates the classes");
        if (!std::isfinite(sum)) throw std::invalid_argument("nonfinite SMO coefficient");
        total = sum;
        load = weighted;
        if (!all_finite(local_g.data(), m)) throw std::invalid_argument("nonfinite SMO gradient");
        previous_delta.resize(static_cast<std::size_t>(m));
        bool any_change = false;
        for (Py_ssize_t k = 0; k < m; ++k) {
            previous_delta[k] = (local_alpha[k] - alpha[ws[k]]) * y[ws[k]];
            any_change |= previous_delta[k] != 0;
            alpha[ws[k]] = local_alpha[k];
            move.set(ws[k], alpha[ws[k]], C[ws[k]], y[ws[k]]);
        }
        if (any_change) {
            if (exact) points.add(g, m, [&](Py_ssize_t i) { return ws[i]; }, [&](Py_ssize_t i) { return previous_delta[i]; });
            else add_rows(g, rows, ws, previous_delta);
            reconstructed = false;
            force_full_pair = false;
        } else {
            if (force_full_pair) break;  // Numerical stall: never claim convergence.
            force_full_pair = true;
        }
        previous = std::move(ws);
        if (++outer_steps == rounds_before_widening) width = wide;
        if (outer_steps % 16 == 0) {
            threads.check_signals();
            if (hard && exact && touching())
                throw std::invalid_argument("no hyperplane separates the classes");
        }
    }
    if (!reconstructed) refresh();
    // A gap below 2 belongs to a plane that separates the classes: `tol` is below the rounding of the gradient.
    if (hard && !converged && iterations < budget && !(extremes(move, g).gap() < 2))
        throw std::invalid_argument("no hyperplane separates the classes");
    return {intercept(alpha, C, y, g, n), extremes(move, g).gap(), iterations, converged};
}

PyObject* py_solve(PyObject*, PyObject* args) {
    PyObject *yo, *co, *dio, *ao, *go, *fetch, *stop = nullptr, *head = nullptr, *tail = nullptr;
    double tol, tau;
    // A pair's second range never starts at 0, which therefore stands for a Gram of its own.
    Py_ssize_t budget, width, retained_rows = 0, wide = 0, first = 0, split = 0, second = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOdnnd|nnO(nnn)OO:solve", &yo, &co, &dio, &ao, &go, &fetch,
                          &tol, &budget, &width, &tau, &retained_rows, &wide, &stop, &first, &split, &second, &head, &tail))
        return nullptr;
    if (!std::isfinite(tol) || tol <= 0 || !std::isfinite(tau) || tau <= 0 || budget < 0 || width < 2) {
        PyErr_SetString(PyExc_ValueError, "tol and tau must be positive and finite; max_iter >= 0; working_set_size >= 2");
        return nullptr;
    }
    Buffer y, C, diag, alpha, gram, positive, negative;
    Span span{0, 0, 0, 0};
    if (!get_buffer(yo, y, false, "y", 'd', 1) || !get_buffer(co, C, false, "C", 'd', 1) ||
        !get_buffer(dio, diag, false, "k_diag", 'd', 1) || !get_buffer(ao, alpha, true, "alpha", 'd', 1)) return nullptr;
    const auto n = y.view.shape[0];
    if (n < 2 || C.view.shape[0] != n || diag.view.shape[0] != n || alpha.view.shape[0] != n) {
        PyErr_SetString(PyExc_ValueError, "y, C, k_diag and alpha must have the same length of at least two"); return nullptr;
    }
    width = std::min(width, n);
    if (PyTuple_GET_SIZE(args) == 10) retained_rows = width;
    if (retained_rows < width || retained_rows > n) {
        PyErr_SetString(PyExc_ValueError, "retained_rows must be between working-set width and n_samples"); return nullptr;
    }
    // A wider set must fit the row cache, which a Gram does not use.
    wide = std::max(width, std::min(wide, go != Py_None ? n : retained_rows));
    if (retained_rows > PY_SSIZE_T_MAX / n / static_cast<Py_ssize_t>(sizeof(float))) {
        PyErr_SetString(PyExc_OverflowError, "kernel row cache is too large"); return nullptr;
    }
    if (go != Py_None) {
        if (!get_buffer(go, gram, false, "gram", 'f', 2)) return nullptr;
        const auto size = gram.view.shape[0];
        if (gram.view.shape[1] != size || (second == 0 && size != n)) {
            PyErr_SetString(PyExc_ValueError, "gram must have shape (n_samples, n_samples)"); return nullptr;
        }
        if (second == 0) span = {n, 0, n, 0};
        else {
            // The pair occupies [first, first + split) and [second, second + n - split).
            if (split <= 0 || split >= n || first < 0 || first > size - split || second < first + split || second > size - (n - split)) {
                PyErr_SetString(PyExc_ValueError, "pair spans must be disjoint, ordered ranges of the gram"); return nullptr;
            }
            span = {size, first, split, second - first - split};
        }
    } else if (!PyCallable_Check(fetch)) {
        PyErr_SetString(PyExc_TypeError, "fetch_rows must be callable when gram is None"); return nullptr;
    }
    Points points;
    if (tail) {
        if (!get_buffer(head, positive, false, "samples", 'd', 2) || !get_buffer(tail, negative, false, "samples", 'd', 2)) return nullptr;
        points = {positive.data<const double>(), negative.data<const double>(), positive.view.shape[0], positive.view.shape[1]};
        if (points.split + negative.view.shape[0] != n || negative.view.shape[1] != points.features || !points) {
            PyErr_SetString(PyExc_ValueError, "samples must hold n_samples rows of equal length"); return nullptr;
        }
    }
    if (overlaps(alpha, y) || overlaps(alpha, C) || overlaps(alpha, diag) || overlaps(alpha, gram) ||
        overlaps(alpha, positive) || overlaps(alpha, negative)) {
        PyErr_SetString(PyExc_ValueError, "alpha output must not overlap inputs"); return nullptr;
    }
    return run(stop, [&](AllowThreads& threads) {
        return optimize(y.data<const double>(), C.data<const double>(), diag.data<const double>(), alpha.data<double>(), n,
                        gram.data<const float>(), fetch, points, tol, budget, width, wide, tau, retained_rows, span, second > 0, threads);
    });
}
PyObject* py_finite(PyObject*, PyObject* object) {
    Buffer values;
    if (!get_buffer(object, values, false, "gram", 'f', 2)) return nullptr;
    bool ok;
    { AllowThreads threads; ok = all_finite(values.data<const float>(), values.view.len / 4); }
    return PyBool_FromLong(ok);
}
PyMethodDef methods[] = {
    {"all_finite", py_finite, METH_O, "Whether a float32 matrix holds only finite values."},
    {"solve", py_solve, METH_VARARGS, "Exact hierarchical C-SVC solver with batched kernel-row requests."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_smo_block_native", nullptr, -1, methods};
}  // namespace
PyMODINIT_FUNC PyInit__smo_block_native() {
    PyObject* m = PyModule_Create(&module);
    // The version of these functions that block_smo.py expects. Dated benchmark scripts
    // read SUPPORTS_ROW_CACHE.
    if (m && (PyModule_AddIntConstant(m, "INTERFACE", 2) < 0 ||
              PyModule_AddIntConstant(m, "SUPPORTS_ROW_CACHE", 1) < 0)) Py_CLEAR(m);
    return m;
}
