// Parallel float64 reductions on original float32/float64 Ridge inputs.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>
#include "_coordinate_gram.h"
#include "_gram_product.h"

PyMODINIT_FUNC PyInit__ridge_metal_native();  // in _ridge_metal_native.mm

namespace {
// NumPy's longdouble ("g") is the same binary64 on Apple silicon.
bool binary64(const Py_buffer& v) {
    return v.format && v.itemsize == 8 && (!std::strcmp(v.format, "d") || !std::strcmp(v.format, "g"));
}

struct Buffer {
    Py_buffer v{};
    ~Buffer() { if (v.obj) PyBuffer_Release(&v); }
    bool get(PyObject* object, int ndim, Py_ssize_t count = -1, bool either_order = false) {
        const int order = either_order ? PyBUF_ANY_CONTIGUOUS : PyBUF_C_CONTIGUOUS;
        if (PyObject_GetBuffer(object, &v, order | PyBUF_FORMAT) < 0) return false;
        const bool f64 = binary64(v);
        const bool f32 = v.format && std::strcmp(v.format, "f") == 0 && v.itemsize == 4;
        if ((!f64 && !(ndim == 2 && f32)) || v.ndim != ndim || !v.shape ||
            !PyBuffer_IsContiguous(&v, either_order ? 'A' : 'C') || !v.buf || v.len <= 0 ||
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

// Copy a list of feature numbers, all of which must exist.
bool read_features(PyObject* object, size_t limit, std::vector<int64_t>& out) {
    Py_buffer v;
    if (PyObject_GetBuffer(object, &v, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) return false;
    bool valid = v.ndim == 1 && v.shape[0] > 0 && v.itemsize == 8 && v.format
        && (!std::strcmp(v.format, "l") || !std::strcmp(v.format, "q"));
    if (valid) {
        out.resize(size_t(v.shape[0]));
        std::memcpy(out.data(), v.buf, size_t(v.len));
        for (const int64_t j : out) valid &= j >= 0 && size_t(j) < limit;
    }
    PyBuffer_Release(&v);
    if (!valid) PyErr_SetString(PyExc_ValueError, "Invalid feature numbers");
    return valid;
}

struct Job {
    const void* x;
    const double *y, *coef, *xoff, *weight;
    double yoff;
    size_t n, d, parts;
    double* partial;
    bool columns;    // column-major
};

inline float64x2_t load2(const double* src) { return vld1q_f64(src); }
inline float64x2_t load2(const float* src) { return vcvt_f64_f32(vld1_f32(src)); }

template <typename T, bool Center, bool Stock = false>
inline float64x2_t features(const T* row, const double* offset, size_t j) {
    const auto x = load2(row+j);
    if constexpr (Center) {
        auto centered = vsubq_f64(x, vld1q_f64(offset+j));
        if constexpr (Stock && sizeof(T) == 4) return vcvt_f64_f32(vcvt_f32_f64(centered));
        return centered;
    }
    return x;
}

enum class Product { Sum, Gradient, Forward, Statistics, StockStatistics };

template <Product Op>
constexpr bool with_energy = Op == Product::Statistics || Op == Product::StockStatistics;

// Four neighboring rows can share the offsets, coefficient loads and partial
// sums. This matters once a single feature vector occupies much of L1 cache.
// Rows contribute to each feature in the same order for either group size.
template <typename T, Product Op, bool Center, size_t Rows>
inline void reduce_rows(const Job& job, size_t first, double* sum) {
    const size_t d = job.d;
    const T* rows = static_cast<const T*>(job.x) + first*d;
    constexpr bool stock = Op == Product::StockStatistics;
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
                    auto value = features<T,Center,stock>(rows+h*d, job.xoff, col);
                    dots[h][q] = vfmaq_f64(dots[h][q], value, coef);
                }
            }
        }
        for (size_t h=0; h<Rows; ++h) {
            const auto* s = dots[h];
            double fitted = vaddvq_f64(vaddq_f64(vaddq_f64(s[0],s[1]),vaddq_f64(s[2],s[3])));
            for (size_t k=j; k<d; ++k) {
                double centered = double(rows[h*d+k]) - (Center ? job.xoff[k] : 0.);
                if constexpr (stock) centered = T(centered);
                fitted += centered * job.coef[k];
            }
            if constexpr (Op == Product::Forward) job.partial[first+h] = scales[h]*fitted;
            else {
                double target = job.y ? job.y[first+h]-job.yoff : 0.;
                if constexpr (stock) target = T(target);
                const double residual = target - fitted;
                scales[h] *= residual;
                if constexpr (with_energy<Op>) sum[d] += scales[h]*residual;
            }
        }
    }
    if constexpr (Op != Product::Forward) {
        size_t j=0;
        for (; j+1<d; j+=2) {
            auto total = vld1q_f64(sum+j);
            for (size_t h=0; h<Rows; ++h) {
                total = vfmaq_n_f64(total, features<T,Center,stock>(rows+h*d, job.xoff, j), scales[h]);
            }
            vst1q_f64(sum+j, total);
        }
        for (; j<d; ++j) {
            for (size_t h=0; h<Rows; ++h) {
                double centered = double(rows[h*d+j]) - (Center ? job.xoff[j] : 0.);
                if constexpr (stock) centered = T(centered);
                sum[j] += scales[h]*centered;
            }
        }
    }
}

// A column-major design is read in blocks of rows whose residuals fit the L1 cache.
constexpr size_t kBlockRows = 1024;

template <typename T, Product Op, bool Center>
void reduce_columns(const Job& job, size_t first, size_t count, double* sum) {
#pragma clang fp reassociate(on) contract(fast)
    double scales[kBlockRows];
    const T* x = static_cast<const T*>(job.x) + first;
    if constexpr (Op == Product::Sum) {
        for (size_t i=0; i<count; ++i) scales[i] = job.weight ? job.weight[first+i] : 1.;
    } else {
        double energy = 0.;
        for (size_t i=0; i<count; ++i) scales[i] = job.y ? job.y[first+i]-job.yoff : 0.;
        for (size_t j=0; j<job.d; ++j) if (job.coef[j] != 0.) {
            const T* column = x + j*job.n;
            const double coef = job.coef[j], offset = Center ? job.xoff[j] : 0.;
            for (size_t i=0; i<count; ++i) scales[i] -= coef*(double(column[i])-offset);
        }
        for (size_t i=0; i<count; ++i) {
            const double residual = scales[i];
            if (job.weight) scales[i] *= job.weight[first+i];
            energy += scales[i]*residual;
        }
        if constexpr (with_energy<Op>) sum[job.d] += energy;
    }
    for (size_t j=0; j<job.d; ++j) {
        const T* column = x + j*job.n;
        const double offset = Center ? job.xoff[j] : 0.;
        double total = 0.;
        for (size_t i=0; i<count; ++i) total += scales[i]*(double(column[i])-offset);
        sum[j] += total;
    }
}

template <typename T, Product Op, bool Center>
void accumulate(void* context, size_t part) {
    const auto& job = *static_cast<const Job*>(context);
    size_t row = (job.n/job.parts)*part + std::min(part,job.n%job.parts);
    const size_t end = row + job.n/job.parts + (part < job.n%job.parts);
    double* sum = job.partial;
    if constexpr (Op != Product::Forward) sum += part*(job.d+with_energy<Op>);
    if constexpr (Op != Product::Forward && Op != Product::StockStatistics) if (job.columns) {
        for (; row<end; row+=kBlockRows)
            reduce_columns<T,Op,Center>(job,row,std::min(kBlockRows,end-row),sum);
        return;
    }
    if (job.d >= 4096 || (sizeof(T)==4 && (Op==Product::Gradient || with_energy<Op>) && job.d>=512)) {
        for (; row+4<=end; row+=4) reduce_rows<T,Op,Center,4>(job,row,sum);
    }
    for (; row<end; ++row) reduce_rows<T,Op,Center,1>(job,row,sum);
}

template <typename T>
void run(const Job& job, Product op) {
    auto worker = job.xoff ? accumulate<T,Product::Sum,true> : accumulate<T,Product::Sum,false>;
    if (op == Product::Gradient)
        worker = job.xoff ? accumulate<T,Product::Gradient,true> : accumulate<T,Product::Gradient,false>;
    if (op == Product::Statistics)
        worker = job.xoff ? accumulate<T,Product::Statistics,true> : accumulate<T,Product::Statistics,false>;
    if (op == Product::StockStatistics)
        worker = job.xoff ? accumulate<T,Product::StockStatistics,true> : accumulate<T,Product::StockStatistics,false>;
    if (op == Product::Forward)
        worker = job.xoff ? accumulate<T,Product::Forward,true> : accumulate<T,Product::Forward,false>;
    dispatch_apply_f(job.parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     const_cast<Job*>(&job), worker);
}

PyObject* reduce(PyObject* args, Product op) {
    PyObject *x, *weight, *y = Py_None, *b = Py_None, *offset = Py_None;
    double yoff = 0.;
    if (op == Product::Gradient || op == Product::Statistics || op == Product::StockStatistics) {
        if (!PyArg_ParseTuple(args, "OOOOdO", &x, &y, &b, &offset, &yoff, &weight)) return nullptr;
    } else if (op == Product::Forward) {
        if (!PyArg_ParseTuple(args, "OOOO", &x, &b, &offset, &weight)) return nullptr;
    } else if (!PyArg_ParseTuple(args, "OO|O", &x, &weight, &offset)) return nullptr;
    Buffer xv, yv, bv, offv, wv;
    if (!xv.get(x,2,-1,op != Product::Forward && op != Product::StockStatistics)) return nullptr;
    const Py_ssize_t n = xv.v.shape[0], d = xv.v.shape[1];
    if (!wv.optional(weight,n) || !yv.optional(y,n) || !offv.optional(offset,d) ||
        (op != Product::Sum && !bv.get(b,1,d))) return nullptr;
    // Fixed maximum working set: one feature vector per worker. Each worker
    // reuses the same input row for its dot product and gradient update.
    const size_t parts = std::min({size_t(16), size_t(n), size_t(1+(n*d-1)/32768)});
    try {
        const size_t width = size_t(d) + (op == Product::Statistics || op == Product::StockStatistics);
        std::vector<double> partial(op == Product::Forward ? size_t(n) : parts*width, 0.);
        Job job{xv.v.buf, yv.doubles(), bv.doubles(), offv.doubles(), wv.doubles(), yoff,
                size_t(n),size_t(d),parts,partial.data(),!PyBuffer_IsContiguous(&xv.v,'C')};
        Py_BEGIN_ALLOW_THREADS
        if (xv.v.itemsize == 8) run<double>(job,op);
        else run<float>(job,op);
        if (op != Product::Forward) for (size_t k=1; k<parts; ++k)
            for (size_t j=0; j<width; ++j) partial[j] += partial[k*width+j];
        Py_END_ALLOW_THREADS
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(partial.data()), (op == Product::Forward ? size_t(n) : width)*sizeof(double));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::length_error&) {
        return PyErr_NoMemory();
    }
}

PyObject* gradient(PyObject*, PyObject* args) { return reduce(args,Product::Gradient); }
PyObject* statistics(PyObject*, PyObject* args) { return reduce(args,Product::Statistics); }
PyObject* ols_statistics(PyObject*, PyObject* args) { return reduce(args,Product::StockStatistics); }
PyObject* forward(PyObject*, PyObject* args) { return reduce(args,Product::Forward); }
PyObject* column_sum(PyObject*, PyObject* args) { return reduce(args,Product::Sum); }

// Construct centered row panels that fit in cache. A single SYRK on [X | Y]
// forms both sufficient statistics. Workers read disjoint slices of X, of
// which they can Pick some features. Values are ``across`` apart in a row.
struct Moments {
    const void* x;
    const double *y, *xoff, *yoff, *root;
    const int64_t* features;
    size_t n, d, k, width, stride, parts, panel_rows, down, across;
    double *grams, *panels;
};

template <typename T, bool Stock, bool Pick>
void panel_moments(void* context, size_t part) {
    auto& job = *static_cast<Moments*>(context);
    size_t begin = (job.n/job.parts)*part + std::min(part,job.n%job.parts);
    size_t end = begin + job.n/job.parts + (part < job.n%job.parts);
    double* gram = job.grams + part*job.width*job.width;
    double* panel = job.panels + part*job.stride*job.panel_rows;
    for (size_t first=begin; first<end; first+=job.panel_rows) {
        size_t rows = std::min(job.panel_rows, end-first);
        for (size_t i=0; i<rows; ++i) {
            const auto* src = static_cast<const T*>(job.x) + (first+i)*job.down;
            double* row = panel + i*job.stride;
            double scale = job.root ? job.root[first+i] : 1.;
            size_t j=0;
            if constexpr (Pick) for (; j<job.d; ++j) {
                row[j] = (double(src[size_t(job.features[j])*job.across])-(job.xoff ? job.xoff[j] : 0.))*scale;
            }
            for (; j+1<job.d; j+=2) {
                auto x = load2(src+j);
                if (job.xoff) x = vsubq_f64(x,vld1q_f64(job.xoff+j));
                if constexpr (Stock && sizeof(T)==4) x = vcvt_f64_f32(vcvt_f32_f64(x));
                if (job.root) x = vmulq_n_f64(x,scale);
                vst1q_f64(row+j,x);
            }
            for (; j<job.d; ++j) {
                const double centered = double(src[j])-(job.xoff ? job.xoff[j] : 0.);
                row[j] = (Stock ? T(centered) : centered)*scale;
            }
            for (j=0; j<job.k; ++j) {
                const double centered = job.y[(first+i)*job.k+j]-(job.yoff ? job.yoff[j] : 0.);
                row[job.d+j] = (Stock ? T(centered) : centered)*scale;
            }
        }
        gram_product(CblasRowMajor, int(job.width), int(rows), panel, int(job.stride), first!=begin,
                     gram, int(job.width));
    }
}

template <bool Stock = false, size_t MaxFeatures = Stock ? 512 : 256>
PyObject* moments(PyObject*, PyObject* args) {
    PyObject *x, *y, *xoff, *yoff, *root, *picked = nullptr;
    if (!PyArg_ParseTuple(args, "OOOOO|O", &x,&y,&xoff,&yoff,&root,&picked)) return nullptr;
    Buffer xv,yv,ox,oy,rv;
    if (!xv.get(x,2,-1,picked) || !yv.get(y,2)) return nullptr;
    const size_t n=xv.v.shape[0], columns=xv.v.shape[1], k=yv.v.shape[1];
    std::vector<int64_t> chosen;
    if (picked && !read_features(picked,columns,chosen)) return nullptr;
    const size_t d = picked ? chosen.size() : columns;
    const bool by_column = !PyBuffer_IsContiguous(&xv.v,'C');
    if (size_t(yv.v.shape[0])!=n || yv.v.itemsize!=8 || d>MaxFeatures || k>8 || (Stock && (root!=Py_None || picked))) {
        PyErr_SetString(PyExc_ValueError,"Unexpected dimensions or dtype for Ridge moments");
        return nullptr;
    }
    if (!ox.optional(xoff,d) || !oy.optional(yoff,k) || !rv.optional(root,n)) return nullptr;
    const size_t width=d+k, stride=(width+7)/8*8;
    const size_t rows=std::min(n,std::clamp<size_t>(65536/stride,128,1024));
    const size_t parts=std::min({size_t(12), n, size_t(1+(n*d-1)/32768)});
    try {
        std::vector<double> grams(parts*width*width), panels(parts*rows*stride);
        Moments job{xv.v.buf,yv.doubles(),ox.doubles(),oy.doubles(),rv.doubles(),chosen.data(),
                    n,d,k,width,stride,parts,rows,by_column ? 1 : columns,by_column ? n : 1,grams.data(),panels.data()};
        Py_BEGIN_ALLOW_THREADS
        auto worker = xv.v.itemsize==8 ? (picked ? panel_moments<double,Stock,true> : panel_moments<double,Stock,false>)
                                       : (picked ? panel_moments<float,Stock,true> : panel_moments<float,Stock,false>);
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
    if (!data.get(object,2,-1,true)) return nullptr;
    bool ok;
    const size_t count=data.v.len/data.v.itemsize;
    Py_BEGIN_ALLOW_THREADS
    ok = data.v.itemsize==8 ? finite_array<double>(data.v.buf,count)
                            : finite_array<float>(data.v.buf,count);
    Py_END_ALLOW_THREADS
    return PyBool_FromLong(ok);
}

// Prove that every value lies on a bounded binary lattice. A sampled
// check in Python avoids this scan on ordinary floating-point designs.
template <typename T>
bool on_lattice(const T* values, size_t size, double inverse_step, double bound) {
    const auto maximum = vdupq_n_f64(bound);
    size_t i=0;
    for (; i+1<size; i+=2) {
        auto scaled = vmulq_n_f64(load2(values+i), inverse_step);
        auto integer = vceqq_f64(scaled, vrndq_f64(scaled));
        auto bounded = vcleq_f64(vabsq_f64(scaled), maximum);
        if (!vminvq_u32(vreinterpretq_u32_u64(vandq_u64(integer,bounded)))) return false;
    }
    if (i<size) {
        double scaled = values[i]*inverse_step;
        return std::abs(scaled)<=bound && scaled==std::trunc(scaled);
    }
    return true;
}

PyObject* lattice(PyObject*, PyObject* args) {
    PyObject* input;
    double inverse_step, bound;
    if (!PyArg_ParseTuple(args, "Odd", &input, &inverse_step, &bound)) return nullptr;
    Buffer data;
    if (!data.get(input,2)) return nullptr;
    const size_t size = data.v.len/data.v.itemsize;
    bool exact;
    Py_BEGIN_ALLOW_THREADS
    exact = data.v.itemsize==8 ? on_lattice(data.doubles(),size,inverse_step,bound)
        : on_lattice(static_cast<const float*>(data.v.buf),size,inverse_step,bound);
    Py_END_ALLOW_THREADS
    return PyBool_FromLong(exact);
}

// Copy a design to row order, converting float64 to float32 if the target holds that,
// and report whether float32 results are finite. Large copies run near memory bandwidth
// on several threads; from columns, a worker reads eight or 16 at a time and fills one
// cache line per row.
struct Copy {
    const void* source;
    void* target;
    size_t n, d, step;
    bool columns;
    std::atomic<bool> finite;
};
template <typename S, typename T>
void copy_part(void* context, size_t part) {
    auto& job = *static_cast<Copy*>(context);
    const S* source = static_cast<const S*>(job.source);
    T* target = static_cast<T*>(job.target);
    const size_t d = job.d, begin = part*job.step, end = std::min(job.n, begin+job.step);
    const size_t block = job.columns ? 64 : 4096;
    constexpr size_t lanes = 64/sizeof(S);
    bool finite = true;
    for (size_t first=begin; first<end; first+=block) {
        const size_t last = std::min(end, first+block);
        if (job.columns) {
            size_t j=0;
            for (; j+lanes<=d; j+=lanes)
                for (size_t i=first; i<last; ++i)
                    for (size_t q=0; q<lanes; ++q) target[i*d+j+q] = T(source[(j+q)*job.n+i]);
            for (; j<d; ++j)
                for (size_t i=first; i<last; ++i) target[i*d+j] = T(source[j*job.n+i]);
        } else {
            for (size_t i=first; i<last; ++i) target[i] = T(source[i]);
        }
        if constexpr (sizeof(T) == 4)
            for (size_t k=first*d; k<last*d; ++k) finite &= std::isfinite(target[k]);
    }
    if (!finite) job.finite.store(false, std::memory_order_relaxed);
}

PyObject* copy_rows(PyObject*, PyObject* args) {
    PyObject *x, *out;
    int serial;
    if (!PyArg_ParseTuple(args, "OOp", &x, &out, &serial)) return nullptr;
    Py_buffer in{}, dest{};
    if (PyObject_GetBuffer(x, &in, PyBUF_ANY_CONTIGUOUS | PyBUF_FORMAT) < 0) return nullptr;
    if (PyObject_GetBuffer(out, &dest, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) < 0) {
        PyBuffer_Release(&in);
        return nullptr;
    }
    const auto binary32 = [](const Py_buffer& v) { return v.itemsize == 4 && !std::strcmp(v.format, "f"); };
    const bool columns = !PyBuffer_IsContiguous(&in, 'C');
    const size_t count = in.len/in.itemsize;
    const bool valid = count > 0 && in.ndim == dest.ndim && std::equal(in.shape, in.shape+in.ndim, dest.shape)
        && (!columns || in.ndim == 2)
        && (binary32(dest) ? binary32(in) || binary64(in) : binary64(dest) && binary64(in))
        && reinterpret_cast<uintptr_t>(in.buf) % in.itemsize == 0
        && reinterpret_cast<uintptr_t>(dest.buf) % dest.itemsize == 0;
    bool finite = true;
    if (valid) {
        const size_t n = columns ? in.shape[0] : count, d = columns ? in.shape[1] : 1;
        // Below 50 us one thread is faster, and few threads reach the memory bandwidth.
        const double ns = count*(columns ? .3 : .15);
        const size_t threads = serial || ns < 50e3 ? 1 : std::max(4., 1+ns/60e3);
        const size_t step = threads < 16 ? 1+(n-1)/threads : 32768/d;
        Copy job{in.buf, dest.buf, n, d, std::max(size_t(8), step), columns, {true}};
        const auto work = dest.itemsize == 8 ? copy_part<double,double>
            : in.itemsize == 8 ? copy_part<double,float> : copy_part<float,float>;
        const size_t parts = 1+(n-1)/job.step;
        Py_BEGIN_ALLOW_THREADS
        if (threads == 1)
            for (size_t part=0; part<parts; ++part) work(&job, part);
        else
            dispatch_apply_f(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &job, work);
        Py_END_ALLOW_THREADS
        finite = job.finite.load();
    }
    PyBuffer_Release(&dest);
    PyBuffer_Release(&in);
    if (!valid) {
        PyErr_SetString(PyExc_ValueError, "Invalid format, extent or alignment for a row-major copy");
        return nullptr;
    }
    return PyBool_FromLong(finite);
}

#include "_ridge_block.h"
#include "_ridge_small.h"
#include "_ridge_stream.h"
#include "_coordinate_descent.h"

constexpr auto coordinate_job_name = "mlxlearn.coordinate.host_gram";

struct CoordinateGramJob {
    struct Panel {
        coordinate_gram::Panels* panels;
        size_t index;
    };

    Buffer data;
    std::unique_ptr<coordinate_gram::Panels> panels;
    std::array<Panel, coordinate_gram::Panels::count> jobs;
    dispatch_group_t work = nullptr;

    void wait() {
        if (work && dispatch_group_wait(work, DISPATCH_TIME_NOW)) {
            Py_BEGIN_ALLOW_THREADS
            dispatch_group_wait(work, DISPATCH_TIME_FOREVER);
            Py_END_ALLOW_THREADS
        }
    }
    ~CoordinateGramJob() {
        wait();
        if (work) dispatch_release(work);
    }
};

PyObject* centered_coordinate_gram(const coordinate_gram::Panels& panels, const double* mean) {
    const size_t n = panels.rows, d = panels.columns;
    std::unique_ptr<double[]> result(new double[d*d]);
    Py_BEGIN_ALLOW_THREADS
    for (size_t i=0; i<d; ++i) for (size_t j=0; j<=i; ++j) {
        const double value = panels.value(i, j)-coordinate_gram::mean_product(mean, n, i, j);
        result[i*d+j] = result[j*d+i] = value;
    }
    Py_END_ALLOW_THREADS
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(result.get()), d*d*sizeof(double));
}

PyObject* coordinate_syrk(PyObject*, PyObject* args) {
    PyObject *x, *offset;
    if (!PyArg_ParseTuple(args, "OO", &x, &offset)) return nullptr;
    Buffer data, mean;
    if (!data.get(x, 2) || !mean.optional(offset, data.v.shape[1])) return nullptr;
    const size_t n = data.v.shape[0], d = data.v.shape[1];
    if (data.v.itemsize != 4 || !coordinate_gram::supported(n, d)) Py_RETURN_NONE;
    try {
        coordinate_gram::Panels panels(static_cast<const float*>(data.v.buf), n, d);
        Py_BEGIN_ALLOW_THREADS
        dispatch_apply_f(panels.count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                         &panels, panels.multiply);
        Py_END_ALLOW_THREADS
        return centered_coordinate_gram(panels, mean.doubles());
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

PyObject* coordinate_syrk_start(PyObject*, PyObject* x) {
    try {
        auto job = std::make_unique<CoordinateGramJob>();
        auto& data = job->data;
        if (!data.get(x, 2)) return nullptr;
        const size_t n = data.v.shape[0], d = data.v.shape[1];
        if (data.v.itemsize != 4 || !coordinate_gram::supported(n, d)) Py_RETURN_NONE;
        job->panels = std::make_unique<coordinate_gram::Panels>(static_cast<const float*>(data.v.buf), n, d);
        job->work = dispatch_group_create();
        const auto queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        for (size_t i=0; i<job->jobs.size(); ++i) {
            job->jobs[i] = {job->panels.get(), i};
            dispatch_group_async_f(job->work, queue, &job->jobs[i], [](void* context) {
                const auto& panel = *static_cast<const CoordinateGramJob::Panel*>(context);
                coordinate_gram::Panels::multiply(panel.panels, panel.index);
            });
        }
        auto* capsule = PyCapsule_New(job.get(), coordinate_job_name, [](PyObject* input) {
            delete static_cast<CoordinateGramJob*>(PyCapsule_GetPointer(input, coordinate_job_name));
        });
        if (capsule) job.release();
        return capsule;
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

PyObject* coordinate_syrk_collect(PyObject*, PyObject* args) {
    PyObject *capsule, *offset;
    if (!PyArg_ParseTuple(args, "OO", &capsule, &offset)) return nullptr;
    auto* job = static_cast<CoordinateGramJob*>(PyCapsule_GetPointer(capsule, coordinate_job_name));
    if (!job) return nullptr;
    Buffer mean;
    if (!mean.optional(offset, job->panels->columns)) return nullptr;
    try {
        job->wait();
        return centered_coordinate_gram(*job->panels, mean.doubles());
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

PyObject* metal_runtime(PyObject*, PyObject*) { return PyInit__ridge_metal_native(); }

PyMethodDef methods[] = {
    {"metal_runtime", metal_runtime, METH_NOARGS, "Expose the linked Metal fit functions."},
    {"block_product", block_product, METH_VARARGS, "Batched original-precision Ridge products."},
    {"stream_moments", stream_moments, METH_VARARGS, "Fused Gram, cross products and column sums."},
    {"small_fit", small_fit, METH_VARARGS, "Fit a small unweighted Ridge system."},
    {"all_finite", all_finite, METH_O, "Check a contiguous floating-point design for finite values."},
    {"forward", forward, METH_VARARGS, "Centered, scaled design times a vector."},
    {"column_sum", column_sum, METH_VARARGS, "Weighted column sums."},
    {"gradient", gradient, METH_VARARGS, "Centered weighted gradient in float64."},
    {"moments", moments<>, METH_VARARGS, "Gram and cross moment from centered row panels."},
    {"coordinate_moments", moments<false,1024>, METH_VARARGS, "Gram for dense coordinate descent."},
    {"ols_moments", moments<true>, METH_VARARGS, "Gram and cross moment with input-precision centering."},
    {"statistics", statistics, METH_VARARGS, "Float64 gradient and squared residual norm."},
    {"ols_statistics", ols_statistics, METH_VARARGS, "Residual statistics with input-precision centering."},
    {"coordinate_descent", coordinate_descent, METH_VARARGS, "Dense penalized coordinate descent."},
    {"coordinate_syrk", coordinate_syrk, METH_VARARGS, "Float32 Gram with float64 centering."},
    {"coordinate_syrk_start", coordinate_syrk_start, METH_O, "Start parallel coordinate Gram panels."},
    {"coordinate_syrk_collect", coordinate_syrk_collect, METH_VARARGS, "Collect and center the Gram."},
    {"copy_rows", copy_rows, METH_VARARGS, "Copy a design to row order, as float32 if the target is."},
    {"lattice", lattice, METH_VARARGS, "Check exact multiples of a fixed binary step."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_ridge_cpu_native", nullptr, -1, methods};
}
PyMODINIT_FUNC PyInit__ridge_cpu_native() {
    PyObject* created = PyModule_Create(&module);
    // The version that the load_extension call in Python expects.
    if (created && PyModule_AddIntConstant(created, "INTERFACE", 2) < 0) Py_CLEAR(created);
    return created;
}
