// Included by _ridge_cpu_native.cpp after its Python buffer adapter.
#pragma once

template <typename T>
bool solve_small(const T* x, const T* y, int n, int d, double alpha,
                 bool center, double* panel, T* result) {
    constexpr int maximum_width = 33;
    const int width = d + 1, stride = ((width + 7) / 8) * 8;
    double anchor[maximum_width]{}, mean[maximum_width]{};
    if (center) {
        for (int j=0; j<d; ++j) anchor[j] = x[j];
        anchor[d] = y[0];
        for (int i=0; i<n; ++i) {
            for (int j=0; j<d; ++j) mean[j] += double(x[i*d+j]) - anchor[j];
            mean[d] += double(y[i]) - anchor[d];
        }
        for (int j=0; j<width; ++j) mean[j] /= n;
    }
    for (int i=0; i<n; ++i) {
        for (int j=0; j<d; ++j)
            panel[i*stride+j] = (double(x[i*d+j]) - anchor[j]) - mean[j];
        panel[i*stride+d] = (double(y[i]) - anchor[d]) - mean[d];
    }

    double gram[maximum_width*maximum_width];
    gram_product(CblasRowMajor, width, n, panel, stride, false, gram, width);
    // Extreme exponents need the general solver: squaring a tiny target
    // or feature can underflow even when its fitted coefficient is ordinary.
    for (int j=0; j<width; ++j) {
        const double diag = gram[j*width+j];
        if (!(diag >= 1e-280 && diag <= 1e280)) return false;
    }
    // Measure the condition with every diagonal entry scaled to one. The
    // rounding of Cholesky does not depend on the units of the features.
    double units[maximum_width], norm = 0.;
    for (int i=0; i<d; ++i) units[i] = 1./std::sqrt(gram[i*width+i] += alpha);
    for (int i=0; i<d; ++i) {
        double sum = 0.;
        for (int j=0; j<d; ++j) sum += std::abs(gram[std::max(i,j)*width+std::min(i,j)])*units[j];
        norm = std::max(norm, sum*units[i]);
    }
    // Cholesky with a conservative upper bound on the condition number.
    // For L L' = G, the triangular recurrence bounds each absolute row sum
    // of inv(L). Thus ||inv(G)||₂ <= d * ||inv(L)||∞².
    double inverse_rows[maximum_width], bound = 0.;
    for (int i=0; i<d; ++i) {
        double inverse_row = 1.;
        for (int j=0; j<=i; ++j) {
            double value = gram[i*width+j];
            for (int k=0; k<j; ++k) value -= gram[i*width+k] * gram[j*width+k];
            if (j == i) {
                if (!(value > 0.)) return false;
                gram[i*width+i] = std::sqrt(value);
                inverse_rows[i] = inverse_row / (gram[i*width+i]*units[i]);
                bound = std::max(bound, inverse_rows[i]);
            } else {
                gram[i*width+j] = value / gram[j*width+j];
                inverse_row += std::abs(gram[i*width+j])*units[i] * inverse_rows[j];
            }
        }
    }
    if (!(d * (norm * bound) * bound < 1e7)) return false;

    double* beta = gram + d*width;
    for (int i=0; i<d; ++i) {
        for (int j=0; j<i; ++j) beta[i] -= gram[i*width+j]*beta[j];
        beta[i] /= gram[i*width+i];
    }
    for (int i=d-1; i>=0; --i) {
        for (int j=i+1; j<d; ++j) beta[i] -= gram[j*width+i]*beta[j];
        beta[i] /= gram[i*width+i];
        result[i] = static_cast<T>(beta[i]);
        if (!std::isfinite(result[i])) return false;
    }
    double bias = anchor[d], correction = mean[d];
    if (center) {
        // The stored (possibly float32) coefficients define the predictor.
        // Compensate the small dot products when large translations cancel.
        for (int j=0; j<d; ++j) {
            for (double coordinate : {anchor[j], mean[j]}) {
                const double slope = double(result[j]);
                const double term = -coordinate*slope;
                const double next = bias+term;
                correction += std::abs(bias) >= std::abs(term) ? (bias-next)+term : (term-next)+bias;
                correction += std::fma(-coordinate, slope, -term);
                bias = next;
            }
        }
    }
    result[d] = static_cast<T>(bias+correction);
    return std::isfinite(result[d]);
}

PyObject* small_fit(PyObject*, PyObject* args) {
    PyObject *x, *y;
    double alpha;
    int center;
    if (!PyArg_ParseTuple(args, "OOdp", &x, &y, &alpha, &center)) return nullptr;
    Buffer xv, yv;
    if (!xv.get(x,2) || !yv.get(y,2,xv.v.shape[0])) return nullptr;
    const auto n = xv.v.shape[0], d = xv.v.shape[1];
    if (n > 2048 || d > std::min(Py_ssize_t(32), n) || yv.v.shape[1] != 1
            || yv.v.itemsize != xv.v.itemsize || !(alpha > 0.) || !std::isfinite(alpha))
        Py_RETURN_NONE;
    try {
        std::vector<double> panel(n * ((d+8)/8) * 8);
        double result64[33];
        float result32[33];
        bool ok;
        Py_BEGIN_ALLOW_THREADS
        if (xv.v.itemsize == 8)
            ok = solve_small(xv.doubles(), yv.doubles(), int(n), int(d), alpha, center, panel.data(), result64);
        else
            ok = solve_small(static_cast<const float*>(xv.v.buf), static_cast<const float*>(yv.v.buf),
                             int(n), int(d), alpha, center, panel.data(), result32);
        Py_END_ALLOW_THREADS
        if (!ok) Py_RETURN_NONE;
        const char* data = xv.v.itemsize == 8 ? reinterpret_cast<const char*>(result64)
                                              : reinterpret_cast<const char*>(result32);
        return PyByteArray_FromStringAndSize(data, (d+1)*xv.v.itemsize);
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}
