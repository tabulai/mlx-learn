// Parallel float64 reductions on original float32/float64 Ridge inputs.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
struct Buffer {
    Py_buffer v{};
    ~Buffer() { if (v.obj) PyBuffer_Release(&v); }
    bool get(PyObject* object, int ndim, Py_ssize_t count = -1) {
        if (PyObject_GetBuffer(object, &v, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) return false;
        const bool f64 = v.format && std::strcmp(v.format, "d") == 0 && v.itemsize == 8;
        const bool f32 = v.format && std::strcmp(v.format, "f") == 0 && v.itemsize == 4;
        if ((!f64 && !(ndim == 2 && f32)) || v.ndim != ndim || !v.shape ||
            !PyBuffer_IsContiguous(&v, 'C') || !v.buf || v.len <= 0 ||
            reinterpret_cast<uintptr_t>(v.buf) % v.itemsize || v.shape[0] <= 0 ||
            (ndim == 2 && (v.shape[1] <= 0 || v.shape[0] > PY_SSIZE_T_MAX / v.shape[1])) ||
            v.len / v.itemsize != (ndim == 2 ? v.shape[0]*v.shape[1] : v.shape[0]) ||
            (count >= 0 && v.shape[0] != count)) {
            PyErr_SetString(PyExc_ValueError, "Invalid format, extent or alignment for Ridge reduction");
            return false;
        }
        return true;
    }
    bool optional(PyObject* o, Py_ssize_t count) { return o == Py_None || get(o, 1, count); }
    const double* doubles() const { return static_cast<const double*>(v.buf); }
};

struct Job {
    const void* x;
    const double *y, *coef, *xoff, *weight;
    double yoff;
    size_t n, d, parts;
    double* partial;
};

inline float64x2_t load2(const double* src) { return vld1q_f64(src); }
inline float64x2_t load2(const float* src) { return vcvt_f64_f32(vld1_f32(src)); }

template <typename T, bool Center>
inline float64x2_t features(const T* row, const double* offset, size_t j) {
    const auto x = load2(row+j);
    if constexpr (Center) return vsubq_f64(x, vld1q_f64(offset+j));
    return x;
}

enum class Product { Sum, Gradient, Forward };

// Four neighboring rows can share the offsets, coefficient loads and partial
// sums. This matters once a single feature vector occupies much of L1 cache.
// Rows contribute to each feature in the same order for either group size.
template <typename T, Product Op, bool Center, size_t Rows>
inline void reduce_rows(const Job& job, size_t first, double* sum) {
    const size_t d = job.d;
    const T* rows = static_cast<const T*>(job.x) + first*d;
    double scales[Rows];
    for (size_t h=0; h<Rows; ++h) scales[h] = job.weight ? job.weight[first+h] : 1.;
    if constexpr (Op != Product::Sum) {
        float64x2_t dots[Rows][4]{};
        size_t j=0;
        for (; j+7<d; j+=8) {
            for (size_t q=0; q<4; ++q) {
                const size_t col = j+2*q;
                auto coef = vld1q_f64(job.coef+col);
                for (size_t h=0; h<Rows; ++h) {
                    auto value = features<T,Center>(rows+h*d, job.xoff, col);
                    dots[h][q] = vfmaq_f64(dots[h][q], value, coef);
                }
            }
        }
        for (size_t h=0; h<Rows; ++h) {
            const auto* s = dots[h];
            double fitted = vaddvq_f64(vaddq_f64(vaddq_f64(s[0],s[1]),vaddq_f64(s[2],s[3])));
            for (size_t k=j; k<d; ++k) {
                fitted += (double(rows[h*d+k]) - (Center ? job.xoff[k] : 0.))*job.coef[k];
            }
            if constexpr (Op == Product::Forward) job.partial[first+h] = scales[h]*fitted;
            else scales[h] *= (job.y ? job.y[first+h]-job.yoff : 0.) - fitted;
        }
    }
    if constexpr (Op != Product::Forward) {
        size_t j=0;
        for (; j+1<d; j+=2) {
            auto total = vld1q_f64(sum+j);
            for (size_t h=0; h<Rows; ++h) {
                total = vfmaq_n_f64(total, features<T,Center>(rows+h*d, job.xoff, j), scales[h]);
            }
            vst1q_f64(sum+j, total);
        }
        for (; j<d; ++j) {
            for (size_t h=0; h<Rows; ++h) {
                sum[j] += scales[h]*(double(rows[h*d+j]) - (Center ? job.xoff[j] : 0.));
            }
        }
    }
}

template <typename T, Product Op, bool Center>
void accumulate(void* context, size_t part) {
    const auto& job = *static_cast<const Job*>(context);
    size_t row = (job.n/job.parts)*part + std::min(part,job.n%job.parts);
    const size_t end = row + job.n/job.parts + (part < job.n%job.parts);
    double* sum = job.partial;
    if constexpr (Op != Product::Forward) sum += part*job.d;
    if (job.d >= 4096 || (sizeof(T)==4 && Op==Product::Gradient && job.d>=512)) {
        for (; row+4<=end; row+=4) reduce_rows<T,Op,Center,4>(job,row,sum);
    }
    for (; row<end; ++row) reduce_rows<T,Op,Center,1>(job,row,sum);
}

template <typename T>
void run(const Job& job, Product op) {
    auto worker = job.xoff ? accumulate<T,Product::Sum,true> : accumulate<T,Product::Sum,false>;
    if (op == Product::Gradient)
        worker = job.xoff ? accumulate<T,Product::Gradient,true> : accumulate<T,Product::Gradient,false>;
    if (op == Product::Forward)
        worker = job.xoff ? accumulate<T,Product::Forward,true> : accumulate<T,Product::Forward,false>;
    dispatch_apply_f(job.parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     const_cast<Job*>(&job), worker);
}

PyObject* reduce(PyObject* args, Product op) {
    PyObject *x, *weight, *y = Py_None, *b = Py_None, *offset = Py_None;
    double yoff = 0.;
    if (op == Product::Gradient) {
        if (!PyArg_ParseTuple(args, "OOOOdO", &x, &y, &b, &offset, &yoff, &weight)) return nullptr;
    } else if (op == Product::Forward) {
        if (!PyArg_ParseTuple(args, "OOOO", &x, &b, &offset, &weight)) return nullptr;
    } else if (!PyArg_ParseTuple(args, "OO|O", &x, &weight, &offset)) return nullptr;
    Buffer xv, yv, bv, offv, wv;
    if (!xv.get(x,2)) return nullptr;
    const Py_ssize_t n = xv.v.shape[0], d = xv.v.shape[1];
    if (!wv.optional(weight,n) || !yv.optional(y,n) || !offv.optional(offset,d) ||
        (op != Product::Sum && !bv.get(b,1,d))) return nullptr;
    // Fixed maximum working set: one feature vector per worker. Each worker
    // reuses the same input row for its dot product and gradient update.
    const size_t parts = std::min({size_t(16), size_t(n), size_t(1+(n*d-1)/32768)});
    try {
        std::vector<double> partial(op == Product::Forward ? size_t(n) : parts*size_t(d), 0.);
        Job job{xv.v.buf, yv.doubles(), bv.doubles(), offv.doubles(), wv.doubles(), yoff,
                size_t(n),size_t(d),parts,partial.data()};
        Py_BEGIN_ALLOW_THREADS
        if (xv.v.itemsize == 8) run<double>(job,op);
        else run<float>(job,op);
        if (op != Product::Forward) for (size_t k=1; k<parts; ++k)
            for (size_t j=0; j<size_t(d); ++j) partial[j] += partial[k*size_t(d)+j];
        Py_END_ALLOW_THREADS
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(partial.data()), (op == Product::Forward ? n : d)*sizeof(double));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::length_error&) {
        return PyErr_NoMemory();
    }
}

PyObject* gradient(PyObject*, PyObject* args) { return reduce(args,Product::Gradient); }
PyObject* forward(PyObject*, PyObject* args) { return reduce(args,Product::Forward); }
PyObject* column_sum(PyObject*, PyObject* args) { return reduce(args,Product::Sum); }

// Construct centered row panels that fit in cache. A single SYRK on [X | Y]
// forms both sufficient statistics. Workers read disjoint slices of X.
struct Moments {
    const void* x;
    const double *y, *xoff, *yoff, *root;
    size_t n, d, k, width, stride, parts, panel_rows;
    double *grams, *panels;
};

template <typename T>
void panel_moments(void* context, size_t part) {
    auto& job = *static_cast<Moments*>(context);
    size_t begin = (job.n/job.parts)*part + std::min(part,job.n%job.parts);
    size_t end = begin + job.n/job.parts + (part < job.n%job.parts);
    double* gram = job.grams + part*job.width*job.width;
    double* panel = job.panels + part*job.stride*job.panel_rows;
    for (size_t first=begin; first<end; first+=job.panel_rows) {
        size_t rows = std::min(job.panel_rows, end-first);
        for (size_t i=0; i<rows; ++i) {
            const auto* src = static_cast<const T*>(job.x) + (first+i)*job.d;
            double* row = panel + i*job.stride;
            double scale = job.root ? job.root[first+i] : 1.;
            size_t j=0;
            for (; j+1<job.d; j+=2) {
                auto x = load2(src+j);
                if (job.xoff) x = vsubq_f64(x,vld1q_f64(job.xoff+j));
                if (job.root) x = vmulq_n_f64(x,scale);
                vst1q_f64(row+j,x);
            }
            for (; j<job.d; ++j) row[j] = (double(src[j])-(job.xoff ? job.xoff[j] : 0.))*scale;
            for (j=0; j<job.k; ++j)
                row[job.d+j] = (job.y[(first+i)*job.k+j]-(job.yoff ? job.yoff[j] : 0.))*scale;
        }
        cblas_dsyrk(CblasRowMajor, CblasLower, CblasTrans, int(job.width), int(rows), 1.,
                    panel, int(job.stride), first==begin ? 0. : 1., gram, int(job.width));
    }
}

PyObject* moments(PyObject*, PyObject* args) {
    PyObject *x, *y, *xoff, *yoff, *root;
    if (!PyArg_ParseTuple(args, "OOOOO", &x,&y,&xoff,&yoff,&root)) return nullptr;
    Buffer xv,yv,ox,oy,rv;
    if (!xv.get(x,2) || !yv.get(y,2)) return nullptr;
    const size_t n=xv.v.shape[0], d=xv.v.shape[1], k=yv.v.shape[1];
    if (size_t(yv.v.shape[0])!=n || yv.v.itemsize!=8 || d>256 || k>8) {
        PyErr_SetString(PyExc_ValueError,"Unexpected dimensions or dtype for Ridge moments");
        return nullptr;
    }
    if (!ox.optional(xoff,d) || !oy.optional(yoff,k) || !rv.optional(root,n)) return nullptr;
    const size_t width=d+k, stride=(width+7)/8*8;
    const size_t rows=std::min(n,std::clamp<size_t>(65536/stride,128,1024));
    const size_t parts=std::min({size_t(12), n, size_t(1+(n*d-1)/32768)});
    try {
        std::vector<double> grams(parts*width*width), panels(parts*rows*stride);
        Moments job{xv.v.buf,yv.doubles(),ox.doubles(),oy.doubles(),rv.doubles(),
                    n,d,k,width,stride,parts,rows,grams.data(),panels.data()};
        Py_BEGIN_ALLOW_THREADS
        auto worker = xv.v.itemsize==8 ? panel_moments<double> : panel_moments<float>;
        dispatch_apply_f(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), &job,worker);
        for (size_t i=0; i<width; ++i) {
            for (size_t j=0; j<=i; ++j) {
                double sum=grams[i*width+j];
                for (size_t h=1; h<parts; ++h) sum+=grams[h*width*width+i*width+j];
                grams[i*width+j]=grams[j*width+i]=sum;
            }
        }
        Py_END_ALLOW_THREADS
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(grams.data()),width*width*sizeof(double));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

// Validate C-order arrays in their original precision without allocating a mask.
template <typename T> struct FiniteInput {
    const T* x;
    size_t count, parts;
    unsigned char* ok;
};
template <typename T>
void check_finite(void* context, size_t part) {
    const auto& job = *static_cast<const FiniteInput<T>*>(context);
    const size_t begin = job.count/job.parts*part + std::min(job.count%job.parts,part);
    const size_t end = begin + job.count/job.parts + (part < job.count%job.parts);
    bool valid = true;
    for (size_t j=begin; j<end; ++j) valid &= std::isfinite(job.x[j]);
    job.ok[part] = valid;
}
template <typename T>
bool finite_array(const void* ptr, size_t count) {
    unsigned char ok[16]{};
    const size_t parts = std::min(size_t(16), 1+(count-1)/32768);
    FiniteInput<T> job{static_cast<const T*>(ptr), count, parts, ok};
    dispatch_apply_f(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),
                     &job,check_finite<T>);
    return std::all_of(ok,ok+parts,[](unsigned char v){ return v!=0; });
}
PyObject* all_finite(PyObject*, PyObject* object) {
    Buffer data;
    if (!data.get(object,2)) return nullptr;
    bool ok;
    const size_t count=data.v.len/data.v.itemsize;
    Py_BEGIN_ALLOW_THREADS
    ok = data.v.itemsize==8 ? finite_array<double>(data.v.buf,count)
                            : finite_array<float>(data.v.buf,count);
    Py_END_ALLOW_THREADS
    return PyBool_FromLong(ok);
}

#include "_ridge_block.h"
#include "_ridge_small.h"
#include "_ridge_stream.h"

PyMethodDef methods[] = {
    {"block_product", block_product, METH_VARARGS, "Batched original-precision Ridge products."},
    {"stream_moments", stream_moments, METH_VARARGS, "Fused Gram, cross products and column sums."},
    {"small_fit", small_fit, METH_VARARGS, "Fit a small unweighted Ridge system."},
    {"all_finite", all_finite, METH_O, "Check a C-order floating-point design for finite values."},
    {"forward", forward, METH_VARARGS, "Centered, scaled design times a vector."},
    {"column_sum", column_sum, METH_VARARGS, "Weighted column sums."},
    {"gradient", gradient, METH_VARARGS, "Centered weighted gradient in float64."},
    {"moments", moments, METH_VARARGS, "Gram and cross moment from centered row panels."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_ridge_cpu_native", nullptr, -1, methods};
}
PyMODINIT_FUNC PyInit__ridge_cpu_native() { return PyModule_Create(&module); }
