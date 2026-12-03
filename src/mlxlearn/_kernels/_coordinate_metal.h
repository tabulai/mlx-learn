// Included inside _ridge_metal_native.mm's anonymous namespace.
constexpr auto coordinate_stats_name="mlxlearn.coordinate.metal_statistics";
constexpr uint32_t coordinate_stats_rows=4096, coordinate_stats_block=8;

struct CoordinateStatistics {
    View features, target;
    std::string path;
    std::shared_ptr<Library> lib;
    Borrowed input;
    Buf coefficients, partial;
    id<MTLCommandBuffer> command=nil;
    id<MTLSharedEvent> ready=nil;
    NSException *error=nil;
    dispatch_group_t setup=dispatch_group_create();
    std::unique_ptr<SubmittedInput> pin=std::make_unique<SubmittedInput>();
    uint32_t width;
    bool submitted=false, out_of_memory=false;

    void prepare() noexcept {
        @try {
            try {
                lib=create_library(path.c_str());
                auto pipe=lib->pipeline(@"ridge_coordinate_statistics");
                auto dev=lib->dev;
                input=input_buffer(dev,features,size_t(coordinate_stats_rows)*width*sizeof(float));
                auto response=[dev newBufferWithBytes:target.b.buf length:coordinate_stats_rows*sizeof(float)
                                               options:MTLResourceStorageModeShared];
                if (!response) throw std::bad_alloc();
                coefficients=buffer(dev,(width+2)*sizeof(float),true);
                constexpr uint32_t blocks=coordinate_stats_rows/coordinate_stats_block;
                partial=buffer(dev,size_t(blocks)*(width+2)*2*sizeof(float),true);
                command=[lib->queue commandBuffer];
                ready=[dev newSharedEvent];
                if (!command || !ready) throw Unavailable{};
                [command encodeWaitForEvent:ready value:1];
                auto encoder=[command computeCommandEncoder];
                if (!encoder) throw Unavailable{};
                bind(encoder,input.data,0,input.offset);bind(encoder,response,1);
                bind(encoder,coefficients,2);bind(encoder,partial,3);
                constant(encoder,width,4);
                groups(encoder,pipe,blocks,1,128);
                [encoder endEncoding];
                submitted=true;
                [command commit];
                pin->commit_returned=true;
            } catch (const std::bad_alloc&) {
                out_of_memory=true;
            } catch (const Unavailable&) {
                // The regular solver can still try the runtime Metal kernels.
            }
        } @catch (NSException *exc) {
            error=exc;
        }
    }

    void wait_for_setup() {
        if (dispatch_group_wait(setup,DISPATCH_TIME_NOW)) {
            ReleaseGIL released;
            dispatch_group_wait(setup,DISPATCH_TIME_FOREVER);
        }
    }

    void unblock() {
        if (submitted && ready.signaledValue<1) {
            std::memset(coefficients.contents,0,(width+2)*sizeof(float));
            ready.signaledValue=1;
        }
    }

    ~CoordinateStatistics() {
        wait_for_setup();
        if (!submitted) return;
        @try {
            if (!can_release_input(command,pin->commit_returned)) {
                // A discarded proposal or a validation error must unblock
                // the command before releasing its borrowed training rows.
                unblock();
                ReleaseGIL released;
                [command waitUntilCompleted];
            }
        } @catch (NSException*) { }
        if (input.wrapped && !can_release_input(command,pin->commit_returned)) {
            pin->exported=features.b;
            features.b.obj=nullptr;
            pin->cmd=command;
            pin->next=outstanding;
            outstanding=pin.release();
        }
    }
};

PyObject *coordinate_metal_started(PyObject*,PyObject*) {
    return PyBool_FromLong(device_open_started.load(std::memory_order_relaxed));
}

PyObject *coordinate_statistics_start(PyObject*,PyObject *args) {
    PyObject *x,*y;
    const char *path;
    if (!PyArg_ParseTuple(args,"OOs",&x,&y,&path)) return nullptr;
    return metal_call([&]() -> PyObject* {
        reap_inputs();
        if (device_open_started.load(std::memory_order_relaxed)) Py_RETURN_NONE;
        auto stats=std::make_unique<CoordinateStatistics>();
        auto& xbuf=stats->features;
        xbuf.get(x);
        if (xbuf.b.ndim!=2 || xbuf.b.itemsize!=4) throw Unsupported{};
        const size_t n=xbuf.b.shape[0], d=xbuf.b.shape[1];
        if (!coordinate_gram::supported(n,d) || xbuf.b.len!=Py_ssize_t(n*d*sizeof(float)))
            throw Unsupported{};
        stats->target.vector(y,n);
        if (stats->target.b.itemsize!=4) throw Unsupported{};
        stats->width=uint32_t(d);
        stats->path=path;
        const auto queue=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
        auto *work=stats.get();
        dispatch_group_enter(work->setup);
        dispatch_group_notify(opening_device(),queue,^{
            @autoreleasepool { work->prepare(); }
            dispatch_group_leave(work->setup);
        });
        auto *capsule=PyCapsule_New(work,coordinate_stats_name,[](PyObject *o) {
            delete static_cast<CoordinateStatistics*>(PyCapsule_GetPointer(o,coordinate_stats_name));
        });
        if (!capsule) return nullptr;
        stats.release();
        return Py_BuildValue("(NI)",capsule,coordinate_stats_rows);
    });
}

PyObject *coordinate_statistics_signal(PyObject*,PyObject *args) {
    PyObject *capsule,*coef;
    double shift;
    if (!PyArg_ParseTuple(args,"OOd",&capsule,&coef,&shift)) return nullptr;
    auto *stats=static_cast<CoordinateStatistics*>(PyCapsule_GetPointer(capsule,coordinate_stats_name));
    if (!stats) return nullptr;
    return metal_call([&]() -> PyObject* {
        View rounded;
        rounded.vector(coef,stats->width);
        if (rounded.b.itemsize!=4) throw Unsupported{};
        stats->wait_for_setup();
        if (stats->error) @throw stats->error;
        if (stats->out_of_memory) throw std::bad_alloc();
        if (!stats->pin->commit_returned) Py_RETURN_FALSE;
        auto *values=static_cast<float*>(stats->coefficients.contents);
        std::memcpy(values,rounded.b.buf,stats->width*sizeof(float));
        values[stats->width]=float(shift);
        values[stats->width+1]=float(shift-double(values[stats->width]));
        stats->ready.signaledValue=1;
        if (!library_cache) {
            library_path=stats->path;
            library_cache=stats->lib;
        }
        Py_RETURN_TRUE;
    });
}

PyObject *coordinate_statistics_collect(PyObject*,PyObject *capsule) {
    auto *stats=static_cast<CoordinateStatistics*>(PyCapsule_GetPointer(capsule,coordinate_stats_name));
    if (!stats) return nullptr;
    return metal_call([&]() -> PyObject* {
        stats->wait_for_setup();
        if (!stats->pin->commit_returned || stats->ready.signaledValue<1) Py_RETURN_NONE;
        {
            ReleaseGIL released;
            [stats->command waitUntilCompleted];
        }
        if (stats->command.status!=MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(stats->command.error.localizedDescription.UTF8String ?:
                                     "Metal coordinate residual calculation failed");
        }
        const size_t width=stats->width+2;
        const auto *partial=static_cast<const float*>(stats->partial.contents);
        std::vector<double> values(width);
        for (uint32_t b=0;b<coordinate_stats_rows/coordinate_stats_block;++b)
            for (size_t j=0;j<width;++j)
                values[j]+=double(partial[2*(b*width+j)])+double(partial[2*(b*width+j)+1]);
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(values.data()),width*sizeof(double));
    });
}

PyObject *coordinate_statistics_cancel(PyObject*,PyObject *capsule) {
    auto *stats=static_cast<CoordinateStatistics*>(PyCapsule_GetPointer(capsule,coordinate_stats_name));
    if (!stats) return nullptr;
    return metal_call([&]() -> PyObject* {
        stats->wait_for_setup();
        stats->unblock();
        Py_RETURN_NONE;
    });
}
