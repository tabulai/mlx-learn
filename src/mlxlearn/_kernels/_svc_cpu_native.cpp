// Native SVC kernels, reductions and multiclass aggregation. No NumPy C API is used.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

namespace {

struct Buffer {
    Py_buffer view{};
    bool acquired = false;
    ~Buffer() { if (acquired) PyBuffer_Release(&view); }
};

struct ReleaseGIL {
    PyThreadState* state = PyEval_SaveThread();
    ~ReleaseGIL() { PyEval_RestoreThread(state); }
};

bool get_buffer(PyObject* object, Buffer& buffer, bool writable, const char* name,
                char format, int ndim) {
    int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS;
    if (writable) flags |= PyBUF_WRITABLE;
    if (PyObject_GetBuffer(object, &buffer.view, flags) < 0) return false;
    buffer.acquired = true;
    const auto& v = buffer.view;
    const char actual = v.format && v.format[0] && v.format[1] == '\0' ? v.format[0] : '\0';
    const bool integer = format == 'q' && (actual == 'q' || (actual == 'l' && sizeof(long) == 8));
    const bool floating = format == '*' && (actual == 'f' || actual == 'd');
    const Py_ssize_t size = actual == 'f' ? 4 : 8;
    if (!(actual == format || integer || floating) || v.itemsize != size ||
        v.ndim != ndim || !v.shape || v.len < 0 || !PyBuffer_IsContiguous(&v, 'C') ||
        reinterpret_cast<std::uintptr_t>(v.buf) % static_cast<std::size_t>(size)) {
        PyErr_Format(PyExc_ValueError, "%s has an unsupported dtype, shape, or alignment", name);
        return false;
    }
    Py_ssize_t length = size;
    for (int axis = 0; axis < ndim; ++axis) {
        if (v.shape[axis] < 0 || (v.shape[axis] && length > PY_SSIZE_T_MAX / v.shape[axis])) {
            PyErr_Format(PyExc_ValueError, "%s has invalid buffer dimensions", name);
            return false;
        }
        length *= v.shape[axis];
    }
    const auto address = reinterpret_cast<std::uintptr_t>(v.buf);
    if (v.len != length || (v.len && !v.buf) ||
        static_cast<std::uint64_t>(v.len) > std::numeric_limits<std::uintptr_t>::max() - address) {
        PyErr_Format(PyExc_ValueError, "%s has an inconsistent buffer span", name);
        return false;
    }
    return true;
}

bool overlaps(const Buffer& a, const Buffer& b) {
    if (!a.acquired || !b.acquired || !a.view.len || !b.view.len) return false;
    const auto start_a = reinterpret_cast<std::uintptr_t>(a.view.buf);
    const auto start_b = reinterpret_cast<std::uintptr_t>(b.view.buf);
    return start_a < start_b + b.view.len && start_b < start_a + a.view.len;
}

bool output_safe(const Buffer& output, const Buffer& a, const Buffer& b = Buffer{},
                 const Buffer& c = Buffer{}) {
    if (overlaps(output, a) || overlaps(output, b) || overlaps(output, c)) {
        PyErr_SetString(PyExc_ValueError, "output buffers must not overlap input buffers");
        return false;
    }
    return true;
}

// Neumaier's correction keeps small terms even when a later term is larger
// than the running sum. Preserve nonfinite results without inf-inf corrections.
struct Sum {
    double value = 0.0, correction = 0.0;
    void add(double term) {
        const double total = value + term;
        if (std::isfinite(total)) {
            correction += std::abs(value) >= std::abs(term)
                ? (value - total) + term : (term - total) + value;
        } else {
            correction = 0.0;
        }
        value = total;
    }
    double get() const { return value + correction; }
};

#if defined(__aarch64__)
struct VectorSum {
    float64x2_t value = vdupq_n_f64(0.0), correction = vdupq_n_f64(0.0);
    void add(float64x2_t term) {
        const auto total = vaddq_f64(value, term);
        const auto larger = vcgeq_f64(vabsq_f64(value), vabsq_f64(term));
        const auto error = vbslq_f64(larger,
            vaddq_f64(vsubq_f64(value, total), term),
            vaddq_f64(vsubq_f64(term, total), value));
        correction = vbslq_f64(vcltq_f64(vabsq_f64(total), vdupq_n_f64(INFINITY)),
                               vaddq_f64(correction, error), vdupq_n_f64(0.0));
        value = total;
    }
};

#endif

// Tile rows times one weight vector. Rows go in pairs, which keeps every
// multiply-add unit busy; the sum of a row does not depend on its neighbors.
template <Py_ssize_t count>
void weighted_sums(const float* k, const double* w, Py_ssize_t support, double* out) {
    Py_ssize_t s = 0;
    double sums[count] = {};
#if defined(__aarch64__)
    float64x2_t parts[count][8];
    for (auto& row : parts) for (auto& part : row) part = vdupq_n_f64(0.0);
    for (; s + 16 <= support; s += 16) {
        for (Py_ssize_t r = 0; r < count; ++r) {
            for (int v = 0; v < 4; ++v) {
                const auto x = vld1q_f32(k + r * support + s + 4 * v);
                auto& low = parts[r][2 * v];
                auto& high = parts[r][2 * v + 1];
                low = vfmaq_f64(low, vcvt_f64_f32(vget_low_f32(x)), vld1q_f64(w + s + 4 * v));
                high = vfmaq_f64(high, vcvt_high_f64_f32(x), vld1q_f64(w + s + 4 * v + 2));
            }
        }
    }
    for (Py_ssize_t r = 0; r < count; ++r) {
        auto total = vdupq_n_f64(0.0);
        for (const auto& part : parts[r]) total = vaddq_f64(total, part);
        sums[r] = vaddvq_f64(total);
    }
#endif
    for (Py_ssize_t r = 0; r < count; ++r) {
        for (Py_ssize_t t = s; t < support; ++t) sums[r] += static_cast<double>(k[r * support + t]) * w[t];
        out[r] = sums[r];
    }
}

// Several weight vectors: BLAS on a float64 copy of at most four MiB at a time.
void weighted_products(const float* k, const double* w, double* out,
                       Py_ssize_t rows, Py_ssize_t support, Py_ssize_t pairs) {
    const Py_ssize_t width = std::min<Py_ssize_t>(support, 16384);
    const Py_ssize_t height = std::min<Py_ssize_t>(rows, (4 << 20) / static_cast<Py_ssize_t>(sizeof(double)) / width);
    // Left uninitialized: every element that BLAS reads is converted first.
    const std::unique_ptr<double[]> scratch(new double[static_cast<std::size_t>(height * width)]);
    for (Py_ssize_t top = 0; top < rows; top += height) {
        const int count = static_cast<int>(std::min(height, rows - top));
        for (Py_ssize_t left = 0; left < support; left += width) {
            const Py_ssize_t columns = std::min(width, support - left);
            for (Py_ssize_t r = 0; r < count; ++r) {
                const float* source = k + (top + r) * support + left;
                std::copy(source, source + columns, scratch.get() + r * columns);
            }
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, static_cast<int>(pairs),
                        static_cast<int>(columns), 1.0, scratch.get(), static_cast<int>(columns),
                        w + left * pairs, static_cast<int>(pairs), left ? 1.0 : 0.0,
                        out + top * pairs, static_cast<int>(pairs));
        }
    }
}

PyObject* contract(PyObject*, PyObject* args) {
    PyObject *tile_object, *weight_object, *bias_object, *output_object;
    if (!PyArg_ParseTuple(args, "OOOO", &tile_object, &weight_object, &bias_object, &output_object))
        return nullptr;
    Buffer tile, weights, bias, output;
    if (!get_buffer(tile_object, tile, false, "tile", 'f', 2) ||
        !get_buffer(weight_object, weights, false, "weights", 'd', 2) ||
        !get_buffer(output_object, output, true, "output", 'd', 2) ||
        !get_buffer(bias_object, bias, false, "bias", 'd', 1)) return nullptr;
    const Py_ssize_t rows = tile.view.shape[0], support = tile.view.shape[1];
    const Py_ssize_t pairs = weights.view.shape[1];
    if (weights.view.shape[0] != support || output.view.shape[0] != rows ||
        output.view.shape[1] != pairs || bias.view.shape[0] != pairs) {
        PyErr_SetString(PyExc_ValueError, "contraction buffer shapes do not agree");
        return nullptr;
    }
    if (!output_safe(output, tile, weights, bias)) return nullptr;
    const auto* k = static_cast<const float*>(tile.view.buf);
    const auto* w = static_cast<const double*>(weights.view.buf);
    const auto* b = static_cast<const double*>(bias.view.buf);
    auto* out = static_cast<double*>(output.view.buf);
    if (pairs > std::numeric_limits<int>::max()) {
        PyErr_SetString(PyExc_OverflowError, "too many weight vectors");
        return nullptr;
    }
    try {
        ReleaseGIL unlocked;
        if (!support || !pairs) {
            std::fill(out, out + rows * pairs, 0.0);
        } else if (pairs == 1) {
            Py_ssize_t r = 0;
            for (; r + 2 <= rows; r += 2) weighted_sums<2>(k + r * support, w, support, out + r);
            if (r < rows) weighted_sums<1>(k + r * support, w, support, out + r);
        } else {
            weighted_products(k, w, out, rows, support, pairs);
        }
        for (Py_ssize_t r = 0; r < rows; ++r)
            for (Py_ssize_t p = 0; p < pairs; ++p) out[r * pairs + p] -= b[p];
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    Py_RETURN_NONE;
}

#if defined(__aarch64__)
inline float64x2_t load_pair(const float* x) { return vcvt_f64_f32(vld1_f32(x)); }
inline float64x2_t load_pair(const double* x) { return vld1q_f64(x); }
#endif

// Compensated sum of (x - origin - shift), or of its square, over every entry.
// Eight lanes run independently and are merged with the same compensation.
template <bool squared, class T>
double shifted_sum(const T* x, Py_ssize_t count, double origin, double shift) {
    Sum result;
    Py_ssize_t k = 0;
#if defined(__aarch64__)
    VectorSum parts[4];
    const auto base = vdupq_n_f64(origin), offset = vdupq_n_f64(shift);
    for (; k + 8 <= count; k += 8) {
        for (int v = 0; v < 4; ++v) {
            const auto delta = vsubq_f64(vsubq_f64(load_pair(x + k + 2 * v), base), offset);
            parts[v].add(squared ? vmulq_f64(delta, delta) : delta);
        }
    }
    for (const auto& part : parts) {
        result.add(vgetq_lane_f64(part.value, 0)); result.add(vgetq_lane_f64(part.correction, 0));
        result.add(vgetq_lane_f64(part.value, 1)); result.add(vgetq_lane_f64(part.correction, 1));
    }
#endif
    for (; k < count; ++k) {
        const double delta = (static_cast<double>(x[k]) - origin) - shift;
        result.add(squared ? delta * delta : delta);
    }
    return result.get();
}

template <class T>
double all_variance(const T* x, Py_ssize_t count) {
    // Shift before reduction: large common offsets should not consume the
    // precision needed to resolve gamma on a low-variance design.
    const double origin = static_cast<double>(x[0]);
    const double mean_delta = shifted_sum<false>(x, count, origin, 0.0) / static_cast<double>(count);
    return shifted_sum<true>(x, count, origin, mean_delta) / static_cast<double>(count);
}

PyObject* variance(PyObject*, PyObject* args) {
    PyObject* input_object;
    if (!PyArg_ParseTuple(args, "O", &input_object)) return nullptr;
    Buffer input;
    if (!get_buffer(input_object, input, false, "X", '*', 2)) return nullptr;
    const Py_ssize_t count = input.view.len / input.view.itemsize;
    if (!count) {
        PyErr_SetString(PyExc_ValueError, "variance requires at least one value");
        return nullptr;
    }
    double result;
    {
        ReleaseGIL unlocked;
        result = input.view.itemsize == 4
            ? all_variance(static_cast<const float*>(input.view.buf), count)
            : all_variance(static_cast<const double*>(input.view.buf), count);
    }
    return PyFloat_FromDouble(result);
}

// Compensated column sums taken row by row, so the row-major input streams once.
// Each column performs exactly the additions of a separate top-to-bottom sum.
template <class T>
void means(const T* x, Py_ssize_t rows, Py_ssize_t cols, double* out) {
    std::vector<double> value(static_cast<std::size_t>(cols)), correction(static_cast<std::size_t>(cols));
    double* sum = value.data();
    double* error = correction.data();
    for (Py_ssize_t r = 0; r < rows; ++r) {
        const T* row = x + r * cols;
        for (Py_ssize_t c = 0; c < cols; ++c) {
            const double term = static_cast<double>(row[c]) - static_cast<double>(x[c]);
            const double total = sum[c] + term;
            const bool larger = std::abs(sum[c]) >= std::abs(term);
            const double kept = larger ? sum[c] : term, small = larger ? term : sum[c];
            error[c] += (kept - total) + small;
            sum[c] = total;
        }
    }
    for (Py_ssize_t c = 0; c < cols; ++c)
        out[c] = static_cast<double>(x[c]) + (sum[c] + error[c]) / static_cast<double>(rows);
}

PyObject* column_mean(PyObject*, PyObject* args) {
    PyObject *input_object, *output_object;
    if (!PyArg_ParseTuple(args, "OO", &input_object, &output_object)) return nullptr;
    Buffer input, output;
    if (!get_buffer(input_object, input, false, "X", '*', 2) ||
        !get_buffer(output_object, output, true, "output", 'd', 1)) return nullptr;
    const Py_ssize_t rows = input.view.shape[0], cols = input.view.shape[1];
    if (!rows || output.view.shape[0] != cols) {
        PyErr_SetString(PyExc_ValueError, "column means require rows and a matching output");
        return nullptr;
    }
    if (!output_safe(output, input)) return nullptr;
    auto* out = static_cast<double*>(output.view.buf);
    try {
        ReleaseGIL unlocked;
        if (input.view.itemsize == 4)
            means(static_cast<const float*>(input.view.buf), rows, cols, out);
        else
            means(static_cast<const double*>(input.view.buf), rows, cols, out);
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    Py_RETURN_NONE;
}

// Kernel values as LIBSVM computes them: products and transforms in float64. A fit
// rounds each value once to float32, as LIBSVM's row cache does.
enum Kind { linear, rbf, poly, sigmoid };
struct Kernel {
    int kind;
    double gamma, coef0;
    Py_ssize_t degree, threads;
};

// Beyond this product of gamma and a squared norm, rounding could change an rbf
// exponent by more than 2^-15, and a row would not be at distance zero from its copy.
constexpr double exact_exponents = 0x1p36;

// Up to this product, float32 changes the argument of an exponential or a tanh by at most
// 2^-15. The GPU follows the same rule (fits_float32 in kernels.py).
constexpr double single_exponents = 0x1p7;

template <class T>
T integer_power(T base, Py_ssize_t exponent) {
    T value = 1;
    while (exponent) {
        if (exponent & 1) value *= base;
        exponent >>= 1;
        if (exponent) base *= base;
    }
    return value;
}

// out = op(a) @ op(b) + keep * out for row-major matrices. Callers have checked that sizes fit an int.
void multiply(CBLAS_TRANSPOSE left, CBLAS_TRANSPOSE right, Py_ssize_t rows, Py_ssize_t cols,
              Py_ssize_t depth, const double* a, const double* b, double* out, double keep = 0.0) {
    cblas_dgemm(CblasRowMajor, left, right, static_cast<int>(rows), static_cast<int>(cols),
                static_cast<int>(depth), 1.0, a, static_cast<int>(left == CblasTrans ? rows : depth),
                b, static_cast<int>(right == CblasTrans ? depth : cols), keep, out, static_cast<int>(cols));
}

double squared_norm(const double* x, Py_ssize_t depth) {
    return cblas_ddot(static_cast<int>(depth), x, 1, x, 1);
}

// out = K(a, b). Only rbf reads the squared row norms and the largest norm of any b row.
void kernel_tile(const Kernel& kernel, const double* a, const double* a_norms, Py_ssize_t rows,
                 const double* b, const double* b_norms, double largest, Py_ssize_t cols,
                 Py_ssize_t depth, double* out) {
    multiply(CblasNoTrans, CblasTrans, rows, cols, depth, a, b, out);
    const int count = static_cast<int>(rows * cols);
    if (kernel.kind == linear) return;
    if (kernel.kind == rbf) {
        const double gamma = kernel.gamma;
        for (Py_ssize_t r = 0; r < rows; ++r) {
            double* row = out + r * cols;
            if (gamma * std::max(a_norms[r], largest) <= exact_exponents) {
                for (Py_ssize_t c = 0; c < cols; ++c)
                    row[c] = std::min(0.0, -gamma * (a_norms[r] + b_norms[c] - 2.0 * row[c]));
            } else {
                for (Py_ssize_t c = 0; c < cols; ++c) {
                    vDSP_distancesqD(a + r * depth, 1, b + c * depth, 1, row + c, static_cast<vDSP_Length>(depth));
                    row[c] *= -gamma;
                }
            }
        }
        vvexp(out, out, &count);
        return;
    }
    for (int k = 0; k < count; ++k) out[k] = kernel.gamma * out[k] + kernel.coef0;
    if (kernel.kind == sigmoid) {
        vvtanh(out, out, &count);
    } else if (kernel.degree == 3) {
        for (int k = 0; k < count; ++k) out[k] = out[k] * (out[k] * out[k]);
    } else {
        for (int k = 0; k < count; ++k) out[k] = integer_power(out[k], kernel.degree);
    }
}

// Tile memory that a thread keeps, so that later tiles do not pay for fresh pages.
template <class T, int = 0>
T* scratch(Py_ssize_t count) {
    thread_local std::vector<T> values;
    if (static_cast<Py_ssize_t>(values.size()) < count) values.resize(static_cast<std::size_t>(count));
    return values.data();
}

// One MiB of float64 per tile keeps products, transform and contraction in the L2 cache.
Py_ssize_t tile_rows(Py_ssize_t cols) {
    return std::clamp<Py_ssize_t>((1 << 17) / std::max<Py_ssize_t>(cols, 1), 4, 256);
}

// Run work(0), ..., work(tiles - 1) on at most `threads` threads, and signal handlers
// after every 64 tiles per thread. Sets an exception on failure.
template <class Work>
bool run_tiles(Py_ssize_t tiles, Py_ssize_t threads, const Work& work) {
    struct Job {
        const Work& work;
        Py_ssize_t tiles;
        std::atomic<Py_ssize_t> next{0};
        std::atomic<bool> failed{false};
    } job{work, 0};
    const auto loop = [](void* context, std::size_t) {
        auto& job = *static_cast<Job*>(context);
        try {
            for (Py_ssize_t t; !job.failed && (t = job.next.fetch_add(1)) < job.tiles;) job.work(t);
        } catch (const std::exception&) { job.failed = true; }
    };
    const auto workers = std::max<Py_ssize_t>(1, std::min(threads, tiles));
    while (job.tiles < tiles) {
        job.next = job.tiles;
        job.tiles += std::min(64 * workers, tiles - job.tiles);
        {
            ReleaseGIL unlocked;
            if (workers > 1)
                dispatch_apply_f(static_cast<std::size_t>(workers),
                                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, loop);
            else
                loop(&job, 0);
        }
        if (job.failed) PyErr_NoMemory();
        if (job.failed || PyErr_CheckSignals() < 0) return false;
    }
    return true;
}

// Threads worth waking for a loop that takes one thread this long.
constexpr double serial_ns = 50e3;

Py_ssize_t threads_for(double nanoseconds, Py_ssize_t threads) {
    if (nanoseconds < serial_ns) return 1;
    return std::min(threads, std::max<Py_ssize_t>(4, 1 + static_cast<Py_ssize_t>(nanoseconds / 30e3)));
}

// Run work(r) for every row of a matrix, on several threads if it is large.
template <class Work>
bool each_row(Py_ssize_t rows, Py_ssize_t depth, Py_ssize_t threads, const Work& work) {
    const Py_ssize_t block = std::max<Py_ssize_t>(1, (1 << 16) / depth);
    return run_tiles((rows + block - 1) / block, threads_for(.2 * rows * depth, threads), [&](Py_ssize_t tile) {
        for (Py_ssize_t r = tile * block; r < std::min(rows, (tile + 1) * block); ++r) work(r);
    });
}

// Squared row norms, or false with an exception set.
bool squared_norms(const double* x, Py_ssize_t rows, Py_ssize_t depth, Py_ssize_t threads, std::vector<double>& norms) {
    norms.resize(static_cast<std::size_t>(rows));
    return each_row(rows, depth, threads, [&](Py_ssize_t r) { norms[r] = squared_norm(x + r * depth, depth); });
}

// BLAS and vForce take int sizes; a tile has at least four rows.
bool valid(const Kernel& kernel, std::initializer_list<Py_ssize_t> sizes) {
    bool ok = kernel.kind >= linear && kernel.kind <= sigmoid && kernel.degree >= 0;
    for (auto size : sizes) ok = ok && size >= 0 && size <= std::numeric_limits<int>::max() / 4;
    if (!ok) PyErr_SetString(PyExc_ValueError, "invalid kernel, degree, or matrix dimensions");
    return ok;
}

PyObject* kernel_values(PyObject*, PyObject* args) {
    PyObject *a_object, *b_object, *norms_object, *output_object;
    Kernel kernel;
    if (!PyArg_ParseTuple(args, "OOOiddnnO", &a_object, &b_object, &norms_object, &kernel.kind, &kernel.gamma,
                          &kernel.coef0, &kernel.degree, &kernel.threads, &output_object)) return nullptr;
    const bool gram = b_object == Py_None, given = norms_object != Py_None;
    Buffer a, b, norms, output;
    if (!get_buffer(a_object, a, false, "A", 'd', 2) ||
        (!gram && !get_buffer(b_object, b, false, "B", 'd', 2)) ||
        (given && !get_buffer(norms_object, norms, false, "norms", 'd', 1)) ||
        !get_buffer(output_object, output, true, "output", 'f', 2)) return nullptr;
    const auto& right = gram ? a.view : b.view;
    const Py_ssize_t m = a.view.shape[0], n = right.shape[0], d = a.view.shape[1];
    if (!valid(kernel, {n, d})) return nullptr;
    if (right.shape[1] != d || !d || (given && norms.view.shape[0] != n) ||
        output.view.shape[0] != m || output.view.shape[1] != n) {
        PyErr_SetString(PyExc_ValueError, "kernel buffer shapes do not agree");
        return nullptr;
    }
    if (!output_safe(output, a, b, norms)) return nullptr;
    const auto *A = static_cast<const double*>(a.view.buf), *B = static_cast<const double*>(right.buf);
    auto* out = static_cast<float*>(output.view.buf);
    std::vector<double> a_norms, own;
    const double* b_norms = given ? static_cast<const double*>(norms.view.buf) : nullptr;
    double largest = 0.0;
    if (kernel.kind == rbf) {
        try {
            if (!squared_norms(A, m, d, kernel.threads, a_norms)) return nullptr;
            if (!given && !gram && !squared_norms(B, n, d, kernel.threads, own)) return nullptr;
        } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
        if (!given) b_norms = gram ? a_norms.data() : own.data();
        if (n) largest = *std::max_element(b_norms, b_norms + n);
    }
    // A Gram evaluates row tiles of its upper triangle and mirrors them. The few rows
    // that a solver asks for are split along the samples as well.
    const Py_ssize_t height = gram ? tile_rows(n) : 64, width = gram ? n : 512;
    const Py_ssize_t down = (m + height - 1) / height, across = n ? (n + width - 1) / width : 0;
    const bool ok = run_tiles(down * across, m * n < (1 << 16) ? 1 : kernel.threads, [&](Py_ssize_t tile) {
        const Py_ssize_t top = tile / across * height, rows = std::min(height, m - top);
        const Py_ssize_t from = gram ? top : tile % across * width, cols = std::min(width, n - from);
        double* values = scratch<double>(rows * cols);
        kernel_tile(kernel, A + top * d, a_norms.data() + (a_norms.empty() ? 0 : top), rows,
                    B + from * d, b_norms ? b_norms + from : nullptr, largest, cols, d, values);
        for (Py_ssize_t r = 0; r < rows; ++r)
            for (Py_ssize_t c = 0; c < cols; ++c)
                out[(top + r) * n + from + c] = static_cast<float>(values[r * cols + c]);
        for (Py_ssize_t c = rows; gram && c < cols; ++c)
            for (Py_ssize_t r = 0; r < rows; ++r)
                out[(from + c) * n + top + r] = out[(top + r) * n + from + c];
    });
    if (!ok) return nullptr;
    Py_RETURN_NONE;
}

// out = K(A, B) @ W in float64. With many features nearly all the time goes into the inner
// products, which are about four times faster in float32. `single` queries take them in
// float32 where that is accurate enough.
struct Expansion {
    const Kernel kernel;
    const double *A, *B, *W;
    const Py_ssize_t m, n, d, pairs;
    double* const out;
    // From a sample of the support vectors: in float32, rbf rows are shifted by their mean,
    // which keeps the norms and with them the errors small. Its squared norm for the others.
    std::vector<double> shift;
    double common = 0.0;
    const bool single = kernel.kind != linear && d >= 64 && m >= 32;
    // The sum of the float32 products of so many blocks of features has smaller rounding errors
    // than one product, and still takes less time than float64. The norms of rbf gain nothing.
    const Py_ssize_t blocks = kernel.kind == rbf ? 1 : std::max<Py_ssize_t>(d / 100, 1);

    // The first feature of one of `parts` blocks.
    Py_ssize_t start(Py_ssize_t block, Py_ssize_t parts) const { return block < parts ? d * block / parts / 16 * 16 : d; }

    // Nanoseconds that one thread needs for this many queries.
    double cost(Py_ssize_t rows) const {
        return double(n) * (.2 * d + rows * (single ? 1.0 + .005 * d : 2.0 + .02 * d));
    }

    void sample() {
        shift.assign(static_cast<std::size_t>(d), 0.0);
        const Py_ssize_t step = (n + 63) / 64, used = (n + step - 1) / step;
        for (Py_ssize_t r = 0; r < n; r += step)
            for (Py_ssize_t c = 0; c < d; ++c) shift[c] += B[r * d + c] / used;
        if (kernel.kind == rbf) return;
        common = squared_norm(shift.data(), d);
        std::fill(shift.begin(), shift.end(), 0.0);
    }

    // One row in float32. Returns its squared norm. The variance of the rounding errors in inner
    // products with a row a is about |a|^2 (2^-24 / 3)^2 `spread`, which is stored for whole
    // products and, `next` places later, for blocks: it grows with the number of terms that are
    // added up, three times as fast if one term dominates, since all partial sums are large then.
    // Four times that for whole products, because the errors of long ones can be systematic.
    float convert(const double* x, float* row, float* spread = nullptr, Py_ssize_t next = 0) const {
        const double* by = shift.data();
        float total = 0.0f, largest = 0.0f, densest = 0.0f;
        for (Py_ssize_t block = 0, c = 0; block < blocks; ++block) {
            const Py_ssize_t end = start(block + 1, blocks);
            float32x4_t sums[4] = {}, tops[4] = {};
            for (; c + 16 <= end; c += 16) {
                for (int k = 0; k < 4; ++k) {
                    const Py_ssize_t at = c + 4 * k;
                    const float32x2_t low = vcvt_f32_f64(vsubq_f64(vld1q_f64(x + at), vld1q_f64(by + at)));
                    const float32x4_t four = vcvt_high_f32_f64(low, vsubq_f64(vld1q_f64(x + at + 2), vld1q_f64(by + at + 2)));
                    vst1q_f32(row + at, four);
                    const float32x4_t squares = vmulq_f32(four, four);
                    sums[k] = vaddq_f32(sums[k], squares);
                    tops[k] = vmaxq_f32(tops[k], squares);
                }
            }
            float sum = vaddvq_f32(vaddq_f32(vaddq_f32(sums[0], sums[1]), vaddq_f32(sums[2], sums[3])));
            float top = vmaxvq_f32(vmaxq_f32(vmaxq_f32(tops[0], tops[1]), vmaxq_f32(tops[2], tops[3])));
            for (; c < end; ++c) {
                row[c] = static_cast<float>(x[c] - by[c]);
                sum += row[c] * row[c];
                top = std::max(top, row[c] * row[c]);
            }
            total += sum;
            largest = std::max(largest, top);
            densest = std::max(densest, sum + 2.0f * top);
        }
        if (spread) {
            spread[0] = 4.0f * d * (total + 2.0f * largest);
            spread[next] = float(d) / blocks * densest + blocks * total;
        }
        return total;
    }

    // The largest squared norm of a query for which float32 is accurate enough with support
    // vectors of these squared norms, error spreads and weights, or 0.
    double accurate(const float* norms, const float* spread, const double* w, Py_ssize_t cols) const {
        const double smallest = std::numeric_limits<float>::min(), highest = std::numeric_limits<float>::max();
        // `reach` bounds the part of an argument that depends on the rows.
        const double largest = *std::max_element(norms, norms + cols), reach = kernel.gamma * largest;
        // Decision values are sums of positive and negative terms, so the kernel values must
        // differ by much more than their rounding errors: rows of poly and sigmoid must not
        // have nearly everything in common, and no argument may be nearly constant.
        if (!(kernel.gamma >= smallest && kernel.gamma <= highest && largest >= smallest && largest <= highest &&
              common <= (1.0 - 0x1p-6) * largest)) return 0.0;
        const double constant = std::abs(kernel.coef0);
        if (kernel.kind == poly) {
            const double peak = std::pow(reach + constant, double(kernel.degree));
            if (!(reach >= 0x1p-6 * constant && peak >= 0x1p-64 && peak <= 0x1p96)) return 0.0;
            if (!kernel.degree) return highest;
        } else if (!(reach >= 0x1p-6 && reach <= single_exponents)) {
            return 0.0;
        }
        const double widest = *std::max_element(spread, spread + cols), growth = 1.0 + std::sqrt(widest / largest) / 3.0;
        // Large weights belong to rows that lie close together for their classes. The errors of
        // all tiles may change a decision value by 2^-8; the margins of a model are at 1. Those
        // of sigmoid turned out to be smaller than their estimate.
        const double budget = std::sqrt(0x1p32 * cols / n) * (kernel.kind == sigmoid ? 1.5 : 1.0) / growth;
        const Py_ssize_t power = kernel.kind == poly ? kernel.degree : 1;
        // The largest sum of squared weights over the pairs, by request with short support vectors
        // counting for as much less as their kernel values, and thus the errors, are smaller.
        const auto load = [&](bool by_length) {
            if (pairs == 1 && !by_length) return squared_norm(w, cols);
            double* __restrict sums = scratch<double>(pairs);
            std::fill(sums, sums + pairs, 0.0);
            for (Py_ssize_t c = 0; c < cols; ++c) {
                const double length = norms[c] / largest;
                const double factor = by_length ? integer_power(length, power - 1) * std::max(length, spread[c] / widest) : 1.0;
                for (Py_ssize_t p = 0; p < pairs; ++p) sums[p] += w[c * pairs + p] * w[c * pairs + p] * factor;
            }
            return *std::max_element(sums, sums + pairs);
        };
        const double most = load(false);
        if (kernel.kind == rbf) return budget >= (1.0 + 2.0 * reach) * std::sqrt(most) ? highest : 0.0;
        // The errors of poly and sigmoid grow with the length of the query, too.
        const double root = 1.0 / double(power), other = kernel.kind == poly ? constant : 2.0 / growth;
        const double argument = std::pow(budget * root, root) - other * std::pow(most, .5 * root);
        if (!(argument > 0.0)) return 0.0;
        double limit = argument / kernel.gamma * argument / (kernel.gamma * largest * std::pow(most, root));
        if (limit <= 4.0 * largest) limit *= std::pow(most / load(true), root);
        return std::min(limit, kernel.kind == sigmoid ? single_exponents / kernel.gamma : highest);
    }

    // Whether float32 up to this squared norm pays for queries of these: longer ones are
    // evaluated again in float64, and only one in `share` may be. The errors of rbf do not
    // depend on the queries.
    bool serves(double limit, const float* norms, Py_ssize_t rows, Py_ssize_t share) const {
        if (kernel.kind == rbf || !(limit > 0.0)) return limit > 0.0;
        return share * (rows - std::count_if(norms, norms + rows, [&](float norm) { return norm <= limit; })) <= rows;
    }

    // In how many parts to take the float32 inner products of these queries, or 0 for float64.
    // `limit` is that of whole products and becomes the one of the choice, `split` that of blocks.
    template <class Split>
    Py_ssize_t choose(double& limit, const Split& split, const float* norms, Py_ssize_t rows) const {
        if (serves(limit, norms, rows, 32)) return 1;
        limit = split();
        return serves(limit, norms, rows, 16) ? blocks : 0;
    }

    // target += K(a, b) @ w for float32 rows. `values` has room for rows * cols numbers.
    void contract(const float* a, const float* a_norms, Py_ssize_t rows, const float* b, const float* b_norms,
                  Py_ssize_t cols, const double* w, Py_ssize_t parts, float* values, double* target) const {
        const int count = static_cast<int>(rows * cols);
        const auto gamma = static_cast<float>(kernel.gamma), coef0 = static_cast<float>(kernel.coef0);
        for (Py_ssize_t part = 0; part < parts; ++part) {
            const Py_ssize_t from = start(part, parts), depth = start(part + 1, parts) - from;
            float* product = part ? scratch<float, 1>(count) : values;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(rows), static_cast<int>(cols),
                        static_cast<int>(depth), 1.0f, a + from, static_cast<int>(d), b + from, static_cast<int>(d),
                        0.0f, product, static_cast<int>(cols));
            if (part)
                for (int k = 0; k < count; ++k) values[k] += product[k];
        }
        if (kernel.kind == rbf) {
            for (Py_ssize_t r = 0; r < rows; ++r) {
                float* row = values + r * cols;
                for (Py_ssize_t c = 0; c < cols; ++c)
                    row[c] = std::min(0.0f, -gamma * (a_norms[r] + b_norms[c] - 2.0f * row[c]));
            }
            vvexpf(values, values, &count);
        } else {
            for (int k = 0; k < count; ++k) values[k] = gamma * values[k] + coef0;
            if (kernel.kind == sigmoid) {
                vvtanhf(values, values, &count);
            } else if (kernel.degree == 3) {
                for (int k = 0; k < count; ++k) values[k] = values[k] * (values[k] * values[k]);
            } else {
                for (int k = 0; k < count; ++k) values[k] = integer_power(values[k], kernel.degree);
            }
        }
        if (pairs == 1) {
            double sums[2];
            Py_ssize_t r = 0;
            for (; r + 2 <= rows; r += 2) {
                weighted_sums<2>(values + r * cols, w, cols, sums);
                target[r] += sums[0];
                target[r + 1] += sums[1];
            }
            if (r < rows) {
                weighted_sums<1>(values + r * cols, w, cols, sums);
                target[r] += sums[0];
            }
        } else {
            double* wide = scratch<double>(count);
            std::copy(values, values + count, wide);
            multiply(CblasNoTrans, CblasNoTrans, rows, pairs, cols, wide, w, target, 1.0);
        }
    }

    // target += K(a, b) @ w in float64.
    void contract(const double* a, const double* a_norms, Py_ssize_t rows, const double* b, const double* b_norms,
                  double largest, Py_ssize_t cols, const double* w, double* values, double* target) const {
        kernel_tile(kernel, a, a_norms, rows, b, b_norms, largest, cols, d, values);
        multiply(CblasNoTrans, CblasNoTrans, rows, pairs, cols, values, w, target, 1.0);
    }

    // Repeat the rows that left the range or the accuracy of float32: `longest` is the largest
    // squared norm for which it was judged accurate.
    bool repair(Py_ssize_t top, Py_ssize_t rows, const float* norms, double longest) const {
        std::vector<Py_ssize_t> lost;
        for (Py_ssize_t r = 0; r < rows; ++r) {
            const double* sums = out + (top + r) * pairs;
            const bool finite = std::all_of(sums, sums + pairs, [](double value) { return std::isfinite(value); });
            if (!finite || !(norms[r] <= longest)) lost.push_back(top + r);
        }
        const auto count = static_cast<Py_ssize_t>(lost.size());
        // Accelerate multiplies 2 to 16 rows in the same time, five to nine times that of one row.
        const Py_ssize_t most = tile_rows(n);
        const Py_ssize_t height = std::min(count, most) < 16 ? 1 : std::min(most, std::max<Py_ssize_t>(16, (count + 7) / 8));
        const Py_ssize_t tiles = (count + height - 1) / height;
        return run_tiles(tiles, threads_for(double(count) * n * (2.0 + .02 * d), kernel.threads), [&](Py_ssize_t tile) {
            const double far = std::numeric_limits<double>::infinity();
            const Py_ssize_t from = tile * height, many = std::min(height, count - from);
            double *a = scratch<double>(many * (d + 1 + n + pairs)), *a_norms = a + many * d;
            double *values = a_norms + many, *target = values + many * n;
            for (Py_ssize_t r = 0; r < many; ++r) std::copy_n(A + lost[from + r] * d, d, a + r * d);
            std::fill(a_norms, a_norms + many, far);
            std::fill(target, target + many * pairs, 0.0);
            contract(a, a_norms, many, B, nullptr, far, n, W, values, target);
            for (Py_ssize_t r = 0; r < many; ++r) std::copy_n(target + r * pairs, pairs, out + lost[from + r] * pairs);
        });
    }

    // Batches of queries, and tiles along the support vectors, which are then read only once
    // per batch. Every tile has sums of its own, so results do not depend on the threads.
    bool by_columns(Py_ssize_t tiles, Py_ssize_t block, Py_ssize_t batch) {
        const Py_ssize_t batches = (m + batch - 1) / batch;
        std::vector<double> sums(static_cast<std::size_t>(tiles * batch * pairs));
        std::vector<double> norms(static_cast<std::size_t>(single ? 0 : batch));
        const std::unique_ptr<float[]> near(new float[static_cast<std::size_t>(single ? batch * (d + 1) : 1)]);
        float* near_norms = near.get() + (single ? batch * d : 0);
        if (single) sample();
        for (Py_ssize_t k = 0; k < batches; ++k) {
            std::vector<double> longest(static_cast<std::size_t>(tiles), std::numeric_limits<float>::max());
            const Py_ssize_t top = m * k / batches, rows = m * (k + 1) / batches - top;
            const double* a = A + top * d;
            const bool ok = each_row(rows, d, kernel.threads, [&](Py_ssize_t r) {
                if (single) near_norms[r] = convert(a + r * d, near.get() + r * d);
                else if (kernel.kind == rbf) norms[r] = squared_norm(a + r * d, d);
            }) && run_tiles(tiles, threads_for(cost(rows), kernel.threads), [&](Py_ssize_t tile) {
                const Py_ssize_t end = n * (tile + 1) / tiles;
                double* target = sums.data() + tile * rows * pairs;
                std::fill(target, target + rows * pairs, 0.0);
                for (Py_ssize_t from = n * tile / tiles; from < end; from += block) {
                    const Py_ssize_t cols = std::min(block, end - from);
                    const double *b = B + from * d, *w = W + from * pairs;
                    if (single) {
                        float *values = scratch<float>(cols * (rows + d + 3)), *right = values + cols * rows;
                        float *right_norms = right + cols * d, *spread = right_norms + cols;
                        for (Py_ssize_t c = 0; c < cols; ++c)
                            right_norms[c] = convert(b + c * d, right + c * d, spread + c, cols);
                        double limit = accurate(right_norms, spread, w, cols);
                        const auto split = [&] { return accurate(right_norms, spread + cols, w, cols); };
                        if (const Py_ssize_t parts = choose(limit, split, near_norms, rows)) {
                            longest[tile] = std::min(longest[tile], limit);
                            contract(near.get(), near_norms, rows, right, right_norms, cols, w, parts, values, target);
                            continue;
                        }
                    }
                    double *values = scratch<double>((rows + 1) * (cols + 1)), *own = values + rows * cols;
                    double *left = single ? own + cols : norms.data(), largest = 0.0;
                    for (Py_ssize_t c = 0; c < cols; ++c)
                        largest = std::max(largest, own[c] = kernel.kind == rbf ? squared_norm(b + c * d, d) : 0.0);
                    if (single && kernel.kind == rbf)
                        for (Py_ssize_t r = 0; r < rows; ++r) left[r] = squared_norm(a + r * d, d);
                    contract(a, left, rows, b, own, largest, cols, w, values, target);
                }
            }) && each_row(rows, tiles * pairs, kernel.threads, [&](Py_ssize_t r) {
                double* target = out + (top + r) * pairs;
                for (Py_ssize_t t = 0; t < tiles; ++t)
                    for (Py_ssize_t p = 0; p < pairs; ++p) target[p] += sums[(t * rows + r) * pairs + p];
            });
            if (!ok || (single && !repair(top, rows, near_norms, *std::min_element(longest.begin(), longest.end())))) return false;
        }
        return true;
    }

    // Tiles of queries.
    bool by_rows(Py_ssize_t least) {
        const Py_ssize_t height = std::min(tile_rows(n), (m + least - 1) / least), tiles = (m + height - 1) / height;
        const Py_ssize_t threads = threads_for(cost(m), kernel.threads);
        if (single) {
            sample();
            const std::unique_ptr<float[]> near(new float[static_cast<std::size_t>(n * d)]);  // uninitialized
            std::vector<float> norms(static_cast<std::size_t>(3 * n)), own(static_cast<std::size_t>(m));
            float* spread = norms.data() + n;
            if (!each_row(n, d, kernel.threads, [&](Py_ssize_t r) {
                    norms[r] = convert(B + r * d, near.get() + r * d, spread + r, n);
                })) return false;
            const double whole = accurate(norms.data(), spread, W, n), split = accurate(norms.data(), spread + n, W, n);
            if (split > 0.0)
                return run_tiles(tiles, threads, [&](Py_ssize_t tile) {
                    const Py_ssize_t top = tile * height, rows = std::min(height, m - top);
                    float *values = scratch<float>(rows * (n + d)), *left = values + rows * n, *lengths = own.data() + top;
                    for (Py_ssize_t r = 0; r < rows; ++r) lengths[r] = convert(A + (top + r) * d, left + r * d);
                    double limit = whole;
                    const Py_ssize_t parts = choose(limit, [&] { return split; }, lengths, rows);
                    if (parts)
                        contract(left, lengths, rows, near.get(), norms.data(), n, W, parts, values, out + top * pairs);
                    else  // never rbf, which would read norms
                        contract(A + top * d, nullptr, rows, B, nullptr, 0.0, n, W, scratch<double>(rows * n), out + top * pairs);
                    for (Py_ssize_t r = 0; r < rows; ++r)  // zero for a row that needs no repair
                        lengths[r] = !parts || lengths[r] <= limit ? 0.0f : std::numeric_limits<float>::infinity();
                }) && repair(0, m, own.data(), 0.0);
        }
        std::vector<double> norms(static_cast<std::size_t>(n));
        if (kernel.kind == rbf &&
            !each_row(n, d, kernel.threads, [&](Py_ssize_t r) { norms[r] = squared_norm(B + r * d, d); })) return false;
        const double largest = *std::max_element(norms.begin(), norms.end());
        return run_tiles(tiles, threads, [&](Py_ssize_t tile) {
            const Py_ssize_t top = tile * height, rows = std::min(height, m - top);
            double own[256];
            for (Py_ssize_t r = 0; r < rows; ++r)
                own[r] = kernel.kind == rbf ? squared_norm(A + (top + r) * d, d) : 0.0;
            contract(A + top * d, own, rows, B, norms.data(), largest, n, W, scratch<double>(rows * n),
                     out + top * pairs);
        });
    }

    // A linear expansion collapses to one coefficient vector per pair.
    bool collapsed() {
        std::vector<double> primal(static_cast<std::size_t>(d * pairs));
        {
            ReleaseGIL unlocked;
            multiply(CblasTrans, CblasNoTrans, d, pairs, n, B, W, primal.data());
        }
        const Py_ssize_t height = tile_rows(d);
        const Py_ssize_t threads = threads_for(.05 * m * d * pairs, kernel.threads);
        return run_tiles((m + height - 1) / height, threads, [&](Py_ssize_t tile) {
            const Py_ssize_t top = tile * height;
            multiply(CblasNoTrans, CblasNoTrans, std::min(height, m - top), pairs, d, A + top * d, primal.data(),
                     out + top * pairs);
        });
    }

    // Add to `out`. The sizes were measured on an M4 Max.
    bool evaluate() {
        if (kernel.kind == linear && m > pairs) return collapsed();
        const bool few = m < 256;
        const double work = cost(m);
        // At least so many tiles, whatever the number of threads. They divide the longer side.
        const Py_ssize_t least = work < serial_ns ? 1 : work < 4 * serial_ns ? 4 : 8;
        const Py_ssize_t block = few ? std::max<Py_ssize_t>(64, (1 << 16) / std::max(d, m)) : 256;
        const Py_ssize_t tiles = std::clamp<Py_ssize_t>(1 + (n - 1) / (few ? block : 64), std::min(n, least), 64);
        const Py_ssize_t batch = std::min<Py_ssize_t>({m, 2048, (1 << 22) / (tiles * pairs)});  // 32 MiB of sums
        Py_ssize_t enough = std::clamp<Py_ssize_t>(m, 2048, 4096);
        if (few) enough = least > 1 ? m : 0;
        else if (single) enough = std::min(enough, 2 * m);
        return n >= enough && batch >= std::min<Py_ssize_t>(m, 64) ? by_columns(tiles, block, batch) : by_rows(least);
    }
};

PyObject* decide(PyObject*, PyObject* args) {
    PyObject *a_object, *b_object, *weight_object, *bias_object, *output_object;
    Kernel kernel;
    if (!PyArg_ParseTuple(args, "OOOOiddnnO", &a_object, &b_object, &weight_object, &bias_object, &kernel.kind,
                          &kernel.gamma, &kernel.coef0, &kernel.degree, &kernel.threads, &output_object)) return nullptr;
    Buffer a, b, weights, bias, output;
    if (!get_buffer(a_object, a, false, "A", 'd', 2) || !get_buffer(b_object, b, false, "B", 'd', 2) ||
        !get_buffer(weight_object, weights, false, "weights", 'd', 2) ||
        !get_buffer(bias_object, bias, false, "bias", 'd', 1) ||
        !get_buffer(output_object, output, true, "output", 'd', 2)) return nullptr;
    const Py_ssize_t m = a.view.shape[0], n = b.view.shape[0], d = a.view.shape[1], pairs = weights.view.shape[1];
    if (!valid(kernel, {n, d, pairs})) return nullptr;
    if (b.view.shape[1] != d || !d || !pairs || weights.view.shape[0] != n || bias.view.shape[0] != pairs ||
        output.view.shape[0] != m || output.view.shape[1] != pairs) {
        PyErr_SetString(PyExc_ValueError, "decision buffer shapes do not agree");
        return nullptr;
    }
    if (!output_safe(output, a, b, weights) || !output_safe(output, bias)) return nullptr;
    const auto* rho = static_cast<const double*>(bias.view.buf);
    auto* out = static_cast<double*>(output.view.buf);
    Expansion sum{kernel, static_cast<const double*>(a.view.buf), static_cast<const double*>(b.view.buf),
                  static_cast<const double*>(weights.view.buf), m, n, d, pairs, out, {}};
    std::fill(out, out + m * pairs, 0.0);
    try {
        if (m && n && !sum.evaluate()) return nullptr;
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    for (Py_ssize_t r = 0; r < m; ++r)
        for (Py_ssize_t p = 0; p < pairs; ++p) out[r * pairs + p] -= rho[p];
    Py_RETURN_NONE;
}

PyObject* aggregate(PyObject*, PyObject* args) {
    PyObject *input_object, *output_object;
    Py_ssize_t classes;
    int mode;
    if (!PyArg_ParseTuple(args, "OniO", &input_object, &classes, &mode, &output_object)) return nullptr;
    Buffer input, output;
    if (!get_buffer(input_object, input, false, "decisions", 'd', 2) ||
        !get_buffer(output_object, output, true, "output", mode == 1 ? 'd' : 'q',
                    mode == 1 ? 2 : 1)) return nullptr;
    const Py_ssize_t rows = input.view.shape[0], pairs = input.view.shape[1];
    if (mode < 0 || mode > 2 || classes < 2 || classes > PY_SSIZE_T_MAX / (classes - 1) ||
        classes * (classes - 1) / 2 != pairs || output.view.shape[0] != rows ||
        (mode == 1 && output.view.shape[1] != classes)) {
        PyErr_SetString(PyExc_ValueError, "invalid aggregation mode, class count, or buffer shapes");
        return nullptr;
    }
    if (!output_safe(output, input)) return nullptr;
    const auto* decisions = static_cast<const double*>(input.view.buf);
    try {
        std::vector<Py_ssize_t> votes(static_cast<std::size_t>(classes));
        std::vector<double> confidence(mode ? static_cast<std::size_t>(classes) : 0);
        ReleaseGIL unlocked;
        for (Py_ssize_t row = 0; row < rows; ++row) {
            std::fill(votes.begin(), votes.end(), 0);
            std::fill(confidence.begin(), confidence.end(), 0.0);
            Py_ssize_t pair = 0;
            for (Py_ssize_t i = 0; i < classes; ++i) {
                for (Py_ssize_t j = i + 1; j < classes; ++j, ++pair) {
                    const double value = decisions[row * pairs + pair];
                    // OVO uses >0, whereas OVR maps decision<0 to class j.
                    ++votes[(mode ? !(value < 0.0) : value > 0.0) ? i : j];
                    if (mode) { confidence[i] += value; confidence[j] -= value; }
                }
            }
            Py_ssize_t winner = 0;
            double largest = -std::numeric_limits<double>::infinity();
            for (Py_ssize_t c = 0; c < classes; ++c) {
                double score = static_cast<double>(votes[c]);
                if (mode) score += confidence[c] / (3.0 * (std::abs(confidence[c]) + 1.0));
                if (mode == 1) static_cast<double*>(output.view.buf)[row * classes + c] = score;
                if (score > largest || (std::isnan(score) && !std::isnan(largest))) {
                    largest = score; winner = c;
                }
            }
            if (mode != 1) static_cast<std::int64_t*>(output.view.buf)[row] = winner;
        }
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
      catch (const std::length_error&) { return PyErr_NoMemory(); }
    Py_RETURN_NONE;
}

bool cast_matches(const double* source, const float* snapshot, Py_ssize_t count) {
    Py_ssize_t i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= count; i += 4) {
        const auto converted = vcombine_f32(vcvt_f32_f64(vld1q_f64(source + i)),
                                            vcvt_f32_f64(vld1q_f64(source + i + 2)));
        const auto same = vceqq_u32(vreinterpretq_u32_f32(converted),
                                    vreinterpretq_u32_f32(vld1q_f32(snapshot + i)));
        if (vminvq_u32(same) != UINT32_MAX) return false;
    }
#endif
    for (; i < count; ++i) {
        const float converted = static_cast<float>(source[i]);
        std::uint32_t actual, expected;
        std::memcpy(&actual, &converted, sizeof(actual));
        std::memcpy(&expected, snapshot + i, sizeof(expected));
        if (actual != expected) return false;
    }
    return true;
}

PyObject* matches_float32(PyObject*, PyObject* args) {
    PyObject *source_object, *snapshot_object;
    if (!PyArg_ParseTuple(args, "OO", &source_object, &snapshot_object)) return nullptr;
    Buffer source, snapshot;
    if (!get_buffer(source_object, source, false, "source", '*', 2) ||
        !get_buffer(snapshot_object, snapshot, false, "snapshot", 'f', 2)) return nullptr;
    if (source.view.shape[0] != snapshot.view.shape[0] ||
        source.view.shape[1] != snapshot.view.shape[1]) Py_RETURN_FALSE;
    bool matches;
    {
        ReleaseGIL unlocked;
        const Py_ssize_t count = snapshot.view.len / sizeof(float);
        matches = source.view.itemsize == sizeof(float)
            ? !count || std::memcmp(source.view.buf, snapshot.view.buf,
                                    static_cast<std::size_t>(snapshot.view.len)) == 0
            : cast_matches(static_cast<const double*>(source.view.buf),
                           static_cast<const float*>(snapshot.view.buf), count);
    }
    return PyBool_FromLong(matches);
}

PyMethodDef methods[] = {
    {"kernel", kernel_values, METH_VARARGS,
     "kernel(A, B_or_none, B_norms_or_none, kind, gamma, coef0, degree, threads, output) -> None"},
    {"decide", decide, METH_VARARGS,
     "decide(A, B, weights, bias, kind, gamma, coef0, degree, threads, output) -> None"},
    {"contract", contract, METH_VARARGS, "contract(tile, weights, bias, output) -> None"},
    {"variance", variance, METH_VARARGS, "variance(X) -> float"},
    {"column_mean", column_mean, METH_VARARGS, "column_mean(X, output) -> None"},
    {"aggregate", aggregate, METH_VARARGS, "aggregate(decisions, classes, mode, output) -> None"},
    {"matches_float32", matches_float32, METH_VARARGS,
     "matches_float32(source_float32_or_float64, snapshot_float32) -> bool"},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_svc_cpu_native", "Native SVC arithmetic without NumPy calculations.",
    -1, methods, nullptr, nullptr, nullptr, nullptr
};

}  // namespace

PyMODINIT_FUNC PyInit__svc_cpu_native() {
    PyObject* created = PyModule_Create(&module);
    // The version of these functions that _kernels/svc_cpu.py expects.
    if (created && PyModule_AddIntConstant(created, "INTERFACE", 2) < 0) Py_CLEAR(created);
    return created;
}
