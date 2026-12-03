// Float64 verification of several target columns on the original input.
// Pack one cache-sized row panel, use it for both products in the gradient,
// then reduce disjoint workers' partials in a fixed order.
#pragma once

enum class BlockOp { Forward, Adjoint, Gradient };

struct BlockJob {
    const void* x;
    const double *v, *target, *xoff, *yoff, *scale;
    size_t n, d, k, parts, rows;
    double *data, *work, *output;
    BlockOp op;
};

template <typename T>
void block_worker(void* context, size_t part) {
    auto& job = *static_cast<BlockJob*>(context);
    const size_t d = job.d, k = job.k;
    size_t begin = job.n/job.parts*part + std::min(part, job.n%job.parts);
    const size_t end = begin + job.n/job.parts + (part < job.n%job.parts);
    double* panel = job.data + part*job.rows*d;
    double* res = job.work + part*job.rows*k;
    for (size_t first = begin; first < end; first += job.rows) {
        const size_t rows = std::min(job.rows, end-first);
        const T* original = static_cast<const T*>(job.x) + first*d;
        for (size_t i = 0; i < rows; ++i) {
            const T* src = original+i*d;
            double* dest = panel+i*d;
            size_t j = 0;
            for (; j+1 < d; j+=2) {
                auto value = load2(src+j);
                if (job.xoff) value = vsubq_f64(value, vld1q_f64(job.xoff+j));
                vst1q_f64(dest+j, value);
            }
            if (j < d) dest[j] = double(src[j]) - (job.xoff ? job.xoff[j] : 0.);
        }
        if (job.op != BlockOp::Adjoint) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, int(rows), int(k), int(d),
                        1., panel, int(d), job.v, int(k), 0., res, int(k));
        }
        for (size_t i = 0; i < rows; ++i) {
            const double scale = job.scale ? job.scale[first+i] : 1.;
            for (size_t j = 0; j < k; ++j) {
                const size_t local = i*k+j, global = (first+i)*k+j;
                if (job.op == BlockOp::Adjoint) res[local] = scale*job.v[global];
                else if (job.op == BlockOp::Gradient)
                    res[local] = scale*((job.target[global] - (job.yoff ? job.yoff[j] : 0.)) - res[local]);
                else job.output[global] = scale*res[local];
            }
        }
        if (job.op != BlockOp::Forward) {
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, int(d), int(k), int(rows),
                        1., panel, int(d), res, int(k), first == begin ? 0. : 1.,
                        job.output + part*d*k, int(k));
        }
    }
}

PyObject* block_product(PyObject*, PyObject* args) {
    PyObject *x, *v, *target, *xoff, *yoff, *scales;
    int mode;
    if (!PyArg_ParseTuple(args, "iOOOOOO", &mode, &x, &v, &target, &xoff, &yoff, &scales)) return nullptr;
    if (mode < 0 || mode > 2) {
        PyErr_SetString(PyExc_ValueError, "Invalid block product operation");
        return nullptr;
    }
    const auto op = static_cast<BlockOp>(mode);
    Buffer xv, vv, tv, ox, oy, sv;
    if (!xv.get(x,2)) return nullptr;
    const size_t n = xv.v.shape[0], d = xv.v.shape[1];
    if (!vv.get(v, 2, op == BlockOp::Adjoint ? n : d)) return nullptr;
    const size_t k = vv.v.shape[1];
    if (d > 32768 || n > (1u << 28) || k > 128 || vv.v.itemsize != 8) {
        PyErr_SetString(PyExc_ValueError, "Unsupported dimensions or dtype in Ridge block product");
        return nullptr;
    }
    if (op == BlockOp::Gradient) {
        if (!tv.get(target, 2, n)) return nullptr;
        if (tv.v.itemsize != 8 || size_t(tv.v.shape[1]) != k) {
            PyErr_SetString(PyExc_ValueError, "Incompatible targets in Ridge gradient");
            return nullptr;
        }
    }
    if (!ox.optional(xoff, d) || !oy.optional(yoff, k) || !sv.optional(scales, n)) return nullptr;
    const size_t parts = std::min({size_t(10), n, size_t(1+(n*d-1)/262144)});
    const size_t rows = std::min((n+parts-1)/parts, std::clamp<size_t>(131072/d,32,256));
    const size_t count = (op == BlockOp::Forward ? n : d)*k;
    try {
        std::unique_ptr<double[]> panel(new double[parts*rows*d]), work(new double[parts*rows*k]);
        std::unique_ptr<double[]> output(new double[op == BlockOp::Forward ? count : count*parts]);
        BlockJob job{xv.v.buf, vv.doubles(), tv.doubles(), ox.doubles(), oy.doubles(), sv.doubles(),
                     n, d, k, parts, rows, panel.get(), work.get(), output.get(), op};
        Py_BEGIN_ALLOW_THREADS
        auto worker = xv.v.itemsize == 8 ? block_worker<double> : block_worker<float>;
        dispatch_apply_f(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), &job, worker);
        if (op != BlockOp::Forward) {
            for (size_t p = 1; p < parts; ++p)
                for (size_t j = 0; j < count; ++j) output[j] += output[p*count+j];
        }
        Py_END_ALLOW_THREADS
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(output.get()), count*sizeof(double));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}
