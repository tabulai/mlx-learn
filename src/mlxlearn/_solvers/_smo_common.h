// What the two C-SVC solvers share: buffers, the GIL, and the judgement of a solution.
#pragma once
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>

namespace smo {
constexpr double infinity = std::numeric_limits<double>::infinity();

struct Buffer {
    Py_buffer view{};
    bool acquired = false;
    ~Buffer() { if (acquired) PyBuffer_Release(&view); }
    template <class T> T* data() const { return acquired ? static_cast<T*>(view.buf) : nullptr; }
};

inline bool get_buffer(PyObject* object, Buffer& buffer, bool writable,
                       const char* name, char format, int dimensions) {
    int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS;
    if (writable) flags |= PyBUF_WRITABLE;
    if (PyObject_GetBuffer(object, &buffer.view, flags) < 0) return false;
    buffer.acquired = true;
    const auto& v = buffer.view;
    const Py_ssize_t itemsize = format == 'd' ? sizeof(double) : sizeof(float);
    if (!v.format || v.format[0] != format || v.format[1] != '\0' ||
        v.itemsize != itemsize || v.ndim != dimensions || !v.shape || v.len < 0 ||
        !PyBuffer_IsContiguous(&v, 'C') ||
        reinterpret_cast<std::uintptr_t>(v.buf) % itemsize != 0) {
        PyErr_Format(PyExc_ValueError, "%s must be an aligned C-contiguous native float%d %s",
                     name, int(itemsize * 8), dimensions == 1 ? "vector" : "matrix");
        return false;
    }
    Py_ssize_t bytes = itemsize;
    for (int axis = 0; axis < dimensions; ++axis) {
        if (v.shape[axis] < 0 || (v.shape[axis] && bytes > PY_SSIZE_T_MAX / v.shape[axis])) {
            PyErr_Format(PyExc_ValueError, "%s has invalid buffer dimensions", name);
            return false;
        }
        bytes *= v.shape[axis];
    }
    if (bytes != v.len || (bytes && !v.buf) ||
        static_cast<std::uint64_t>(bytes) > std::numeric_limits<std::uintptr_t>::max() -
            reinterpret_cast<std::uintptr_t>(v.buf)) {
        PyErr_Format(PyExc_ValueError, "%s has inconsistent buffer dimensions", name);
        return false;
    }
    return true;
}

inline bool overlaps(const Buffer& a, const Buffer& b) {
    if (!a.acquired || !b.acquired || !a.view.len || !b.view.len) return false;
    const auto x = reinterpret_cast<std::uintptr_t>(a.view.buf), y = reinterpret_cast<std::uintptr_t>(b.view.buf);
    return x < y + b.view.len && y < x + a.view.len;
}

struct PythonError {};

// Restores the GIL before any Python API call or any Buffer destructor runs.
struct AllowThreads {
    const volatile double* stop;  // nonzero once the caller has given up on this solve
    PyThreadState* state = PyEval_SaveThread();
    explicit AllowThreads(const double* stop = nullptr) : stop(stop) {}
    void restore() { if (state) { PyEval_RestoreThread(state); state = nullptr; } }
    void release() { state = PyEval_SaveThread(); }
    // Signals reach only the main thread, so a solve on another thread is told to stop.
    void check_signals() {
        restore();
        if (stop && *stop != 0) PyErr_SetNone(PyExc_KeyboardInterrupt);
        if (PyErr_Occurred() || PyErr_CheckSignals() < 0) throw PythonError{};
        release();
    }
    ~AllowThreads() { restore(); }
};

// Judges a KKT gap whose gradient was recomputed from alpha. Rounding limits what such
// a gap can show: its sums hold terms of the size alpha * K, and with huge kernel values
// that exceeds a small tolerance at any solution. So when repeated attempts no longer
// improve, a gap that rounding explains is accepted. Any other is given up on later,
// rather than after the whole iteration budget.
class Certificate {
    double tolerance_, unit_ = 0, best_ = infinity;
    int failures_ = 0;
public:
    enum Verdict { accept, retry, stall };
    Certificate(double tolerance, const double* diagonal, Py_ssize_t n) : tolerance_(tolerance) {
        for (Py_ssize_t k = 0; k < n; ++k) unit_ = std::max(unit_, std::abs(diagonal[k]));
        unit_ *= 4 * std::numeric_limits<double>::epsilon();
    }
    Verdict operator()(double gap, const double* alpha, Py_ssize_t n) {
        if (gap < tolerance_) return accept;
        failures_ = gap < 0.5 * best_ ? 0 : failures_ + 1;
        best_ = std::min(best_, gap);
        if (failures_ >= 16 && gap < tolerance_ + unit_ * std::accumulate(alpha, alpha + n, 0.0)) return accept;
        return failures_ < 64 ? retry : stall;
    }
};

// LIBSVM's intercept: the mean over free coefficients, else the middle of the optimal range.
template <class Gradient>
double intercept(const double* alpha, const double* C, const double* y, const Gradient& yg, Py_ssize_t n) {
    double sum = 0, ub = infinity, lb = -infinity;
    Py_ssize_t free_count = 0;
    for (Py_ssize_t k = 0; k < n; ++k) {
        if (C[k] == 0) continue;
        const bool upper = alpha[k] >= C[k], lower = !upper && alpha[k] <= 0;
        if (!upper && !lower) { ++free_count; sum += yg[k]; }
        else if ((upper && y[k] < 0) || (lower && y[k] > 0)) ub = std::min(ub, yg[k]);
        else lb = std::max(lb, yg[k]);
    }
    return free_count ? sum / free_count : (ub + lb) / 2;
}

struct Result { double rho, gap; Py_ssize_t iterations; bool converged; };

// Runs solve(threads) without the GIL and returns (rho, n_iter, converged, gap).
template <class Solve>
PyObject* run(PyObject* stop_object, Solve solve) {
    try {
        Result result;
        Buffer stop;
        if (stop_object && stop_object != Py_None && !get_buffer(stop_object, stop, false, "stop", 'd', 1)) return nullptr;
        { AllowThreads threads(stop.data<const double>()); result = solve(threads); }
        return Py_BuildValue("dnOd", result.rho, result.iterations, result.converged ? Py_True : Py_False, result.gap);
    } catch (const PythonError&) {
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_ValueError, error.what());
    }
    return nullptr;
}
}  // namespace smo
