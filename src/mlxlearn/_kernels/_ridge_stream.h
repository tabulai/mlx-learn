// One pass through the training data forms the Gram, cross products and means.
// This file is included inside _ridge_cpu_native.cpp's anonymous namespace.
struct StreamMoments {
    const void *x, *y;
    const double *weights, *pivot;
    size_t n, d, k, width, stride, parts, panel_rows;
    double *partials, *panels, *response_max;
};

template <typename T, typename Y, bool Weighted, bool Shift>
void stream_block(void* context, size_t part) {
    const auto& job = *static_cast<const StreamMoments*>(context);
    const size_t begin = part * (job.n/job.parts) + std::min(part, job.n%job.parts);
    const size_t end = begin + job.n/job.parts + (part < job.n%job.parts);
    const size_t d = job.d, k = job.k, stride = job.stride;
    double* gram = job.partials + part * job.width * job.width;
    double* panel = job.panels + part * job.panel_rows * stride;
    double* ymax = job.response_max + part*k;
    for (size_t first=begin; first<end; first+=job.panel_rows) {
        const size_t rows = std::min(job.panel_rows, end-first);
        for (size_t i=0; i<rows; ++i) {
            const T* x = static_cast<const T*>(job.x) + (first+i)*d;
            const Y* y = static_cast<const Y*>(job.y) + (first+i)*k;
            double* dest = panel + i*stride;
            const double root = Weighted ? std::sqrt(job.weights[first+i]) : 1.;
            // Multiplication by zero intentionally preserves NaN in ignored
            // rows so that a successful result also validates all inputs.
            size_t j=0;
            for (; j+1<d; j+=2) {
                auto v = load2(x+j);
                if constexpr (Shift) v = vsubq_f64(v,vld1q_f64(job.pivot+j));
                if constexpr (Weighted) v = vmulq_n_f64(v,root);
                vst1q_f64(dest+j,v);
            }
            for (; j<d; ++j) dest[j] = (double(x[j])-(Shift ? job.pivot[j] : 0.))*root;
            for (j=0; j<k; ++j) {
                const double value=y[j];
                ymax[j]=std::max(ymax[j],std::abs(value));
                dest[d+j]=(value-(Shift ? job.pivot[d+j] : 0.))*root;
            }
            dest[d+k] = root;
        }
        cblas_dsyrk(CblasRowMajor,CblasLower,CblasTrans,int(job.width),int(rows),1.,
                    panel,int(stride),first==begin ? 0. : 1.,gram,int(job.width));
    }
}

template<typename T, typename Y>
void invoke_stream(const StreamMoments& job, bool shift) {
    auto worker = job.weights ? (shift ? stream_block<T,Y,true,true> : stream_block<T,Y,true,false>)
                              : (shift ? stream_block<T,Y,false,true> : stream_block<T,Y,false,false>);
    dispatch_apply_f(job.parts,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),
                     const_cast<StreamMoments*>(&job),worker);
}

PyObject* stream_moments(PyObject*, PyObject* args) {
    PyObject *x,*y,*weights,*pivot;
    if (!PyArg_ParseTuple(args,"OOOO",&x,&y,&weights,&pivot)) return nullptr;
    Buffer xv,yv,wv,pv;
    if (!xv.get(x,2) || !yv.get(y,2,xv.v.shape[0])) return nullptr;
    const size_t n=xv.v.shape[0], d=xv.v.shape[1], k=yv.v.shape[1];
    if (d>256 || k>8) {
        PyErr_SetString(PyExc_ValueError,"Unexpected shape or target dtype in Ridge stream");
        return nullptr;
    }
    if (!wv.optional(weights,n) || !pv.optional(pivot,d+k)) return nullptr;
    const size_t width=d+k+1, stride=(width+7)/8*8;
    const size_t parts=std::min({size_t(8),n,size_t(1+(n*d-1)/32768)});
    const size_t rows=std::min((n+parts-1)/parts,size_t(1024));
    try {
        std::unique_ptr<double[]> grams(new double[parts*width*width]);
        std::unique_ptr<double[]> panels(new double[parts*rows*stride]);
        std::vector<double> response_max(parts*k,0.);
        StreamMoments job{xv.v.buf,yv.v.buf,wv.doubles(),pv.doubles(),n,d,k,width,stride,parts,
                          rows,grams.get(),panels.get(),response_max.data()};
        Py_BEGIN_ALLOW_THREADS
        if (xv.v.itemsize==8) {
            if (yv.v.itemsize==8) invoke_stream<double,double>(job,pivot!=Py_None);
            else invoke_stream<double,float>(job,pivot!=Py_None);
        } else {
            if (yv.v.itemsize==8) invoke_stream<float,double>(job,pivot!=Py_None);
            else invoke_stream<float,float>(job,pivot!=Py_None);
        }
        for (size_t i=0; i<width; ++i) {
            for (size_t j=0; j<=i; ++j) {
                double value=grams[i*width+j];
                for (size_t h=1; h<parts; ++h) value+=grams[h*width*width+i*width+j];
                grams[i*width+j]=grams[j*width+i]=value;
            }
        }
        Py_END_ALLOW_THREADS
        // The general solver scales these targets by a power of two before
        // accumulating their moments. Its route also handles underflow.
        for (size_t j=0; j<k; ++j) {
            double maximum=0.;
            for (size_t h=0; h<parts; ++h) maximum=std::max(maximum,response_max[h*k+j]);
            if (maximum>1e70 || (maximum!=0. && maximum<1e-70)) Py_RETURN_NONE;
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(grams.get()),width*width*sizeof(double));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}
