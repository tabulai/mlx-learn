// Precompiled Metal primitives for matrix-free single-target Ridge.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "_ridge_pipeline.h"
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "_coordinate_gram.h"
#include "_ridge_sketch_factor.h"

namespace {
using Buf = id<MTLBuffer>;
using Pipe = id<MTLComputePipelineState>;
using Encoder = id<MTLComputeCommandEncoder>;
constexpr auto capsule_name = "mlxlearn.ridge.precompiled.cg";

struct Unavailable {};
struct Unsupported {};

struct View {
    Py_buffer b{};
    ~View() { if (b.obj) PyBuffer_Release(&b); }
    void get(PyObject *o) {
        if (PyObject_GetBuffer(o, &b, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) throw Unsupported{};
        if (!b.shape || !b.buf || !b.format || b.len <= 0 || !PyBuffer_IsContiguous(&b,'C') ||
            !((b.itemsize == 4 && std::strcmp(b.format,"f")==0) ||
              (b.itemsize == 8 && (std::strcmp(b.format,"d")==0 || std::strcmp(b.format,"g")==0))) ||
            reinterpret_cast<uintptr_t>(b.buf)%b.itemsize) throw Unsupported{};
    }
    void vector(PyObject *o, size_t size, bool require_double=false) {
        get(o);
        if (!(b.ndim==1 || (b.ndim==2 && b.shape[1]==1)) || b.shape[0]!=Py_ssize_t(size) ||
            b.len!=Py_ssize_t(size)*b.itemsize || (require_double && b.itemsize!=8)) throw Unsupported{};
    }
};

struct ReleaseGIL {
    PyThreadState *state=PyEval_SaveThread();
    ~ReleaseGIL() { PyEval_RestoreThread(state); }
};

// Open the device during the host's first validation/centering pass. The
// worker touches no Python objects. Synchronous callers share the same open.
static id<MTLDevice> first_device;
static NSException *device_exception;
static std::atomic<bool> device_open_started{false};

dispatch_group_t opening_device() {
    static dispatch_group_t group;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        device_open_started.store(true, std::memory_order_relaxed);
        group = dispatch_group_create();
        dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                @try {
                    // On a single-GPU Mac the sole device is also the default.
                    // Enumeration avoids the extra default-device lookup.
                    NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
                    first_device = devices.count == 1 && devices.firstObject.hasUnifiedMemory
                        ? devices.firstObject : MTLCreateSystemDefaultDevice();
                }
                @catch(NSException *error) { device_exception = error; }
            }
        });
    });
    return group;
}

PyObject *prepare_device(PyObject*, PyObject*) {
    opening_device();
    Py_RETURN_NONE;
}

struct Library {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLBinaryArchive> archive;
    NSMutableDictionary<NSString*,id<MTLComputePipelineState>> *pipelines;
    Pipe pipeline(NSString *name) {
        // The caller serializes access to the library's pipeline cache.
        Pipe p=pipelines[name];
        if (p) return p;
        id<MTLFunction> f=[lib newFunctionWithName:name];
        if (!f) throw Unavailable{};
        p=ridgePipeline(dev,f,archive,nil);
        if (!p || p.threadExecutionWidth!=32) throw Unavailable{};
        pipelines[name]=p;
        return p;
    }
};

std::shared_ptr<Library> create_library(const char *path) {
    if (device_exception) @throw device_exception;
    auto result=std::make_shared<Library>();
    result->dev=first_device;
    if (!result->dev || !result->dev.hasUnifiedMemory) throw Unavailable{};
    NSString *name=[NSString stringWithUTF8String:path];
    if (!name) throw Unavailable{};
    NSURL *url=[NSURL fileURLWithPath:name];
    // On the first fit, queue creation and the two read-only loads are
    // independent. Join all three before publishing this library. Keep any
    // driver exceptions local to their worker until the caller can handle them.
    NSException *__strong errors[3]={};
    auto *failures=errors;
    dispatch_apply(3, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        @autoreleasepool {
            @try {
                if (i==0) result->archive=ridgeArchive(result->dev,url);
                else if (i==1) result->queue=[result->dev newCommandQueue];
                else result->lib=[result->dev newLibraryWithURL:url error:nil];
            }
            @catch(NSException *error) { failures[i]=error; }
        }
    });
    for (NSException *error : errors) if (error) @throw error;
    if (!result->lib || !result->queue) throw Unavailable{};
    result->pipelines=[[NSMutableDictionary alloc] init];
    return result;
}

// Access the shared cache under the GIL. A first fit may prepare its own
// library without the GIL and publish it after the GPU submission.
std::string library_path;
std::shared_ptr<Library> library_cache;

std::shared_ptr<Library> library(const char *path) {
    if (library_cache && library_path==path) return library_cache;
    {
        ReleaseGIL released;
        dispatch_group_wait(opening_device(), DISPATCH_TIME_FOREVER);
    }
    if (library_cache && library_path==path) return library_cache;
    auto result=create_library(path);
    library_path=path;
    library_cache=result;
    return result;
}

Buf buffer(id<MTLDevice> dev,size_t bytes,bool shared=false) {
    if (!bytes || bytes > dev.maxBufferLength) throw Unavailable{};
    Buf out=[dev newBufferWithLength:bytes options:shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
    if (!out) throw std::bad_alloc();
    return out;
}

struct Borrowed { Buf data=nil; NSUInteger offset=0; bool wrapped=false; };

Borrowed input_buffer(id<MTLDevice> dev,const View &input,size_t bytes=0) {
    const uintptr_t addr=reinterpret_cast<uintptr_t>(input.b.buf);
    if (!bytes) bytes=input.b.len;
    const size_t page=getpagesize();
    if (bytes>dev.maxBufferLength) throw Unavailable{};
    const uintptr_t base=addr-addr%page;
    const size_t offset=addr-base;
    const size_t rounded=(offset+bytes+page-1)/page*page;
    // For ordinary NumPy buffers the large allocation may begin a few bytes
    // into its VM page. Register the enclosing pages only if they are mapped
    // and readable. The kernels receive the true view offset and extents.
    // Py_buffer pins the exporter until the synchronous command completes.
    // Every page in a valid contiguous Python buffer is already readable,
    // including the two endpoint pages. A large NumPy allocation can span
    // many adjacent Mach VM regions. Metal registers the range as a unit.
    if (rounded<=dev.maxBufferLength) {
        Buf borrowed=[dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(base)
                             length:rounded options:MTLResourceStorageModeShared deallocator:nil];
        if (borrowed) return {borrowed,offset,true};
    }
    Buf copy=[dev newBufferWithBytes:input.b.buf length:bytes options:MTLResourceStorageModeShared];
    if (!copy) throw std::bad_alloc();
    return {copy,0};
}

struct SubmittedInput {
    Py_buffer exported{};
    id<MTLCommandBuffer> cmd=nil;
    bool commit_returned=false;
    PyInterpreterState *interpreter=PyInterpreterState_Get();
    SubmittedInput *next=nullptr;
};
// A driver exception during commit/wait can leave execution status unknown.
// Such a submission keeps its Python export until Metal reports completion.
// No Python C API is used from a driver completion callback.
SubmittedInput *outstanding=nullptr;
bool can_release_input(id<MTLCommandBuffer> cmd,bool committed) noexcept {
    @try {
        auto status=cmd.status;
        return status>=MTLCommandBufferStatusCompleted ||
               (!committed && status==MTLCommandBufferStatusNotEnqueued);
    } @catch(NSException*) { return false; }
}
void reap_inputs() {
    auto **slot=&outstanding;
    SubmittedInput *finished=nullptr;
    while(auto *node=*slot) {
        bool done=can_release_input(node->cmd,node->commit_returned);
        if(done && PyInterpreterState_Get()==node->interpreter) {
            *slot=node->next;
            node->next=finished;
            finished=node;
        } else slot=&node->next;
    }
    // Releasing an arbitrary exporter can re-enter this module from Python.
    while(finished) {
        auto *node=finished;
        finished=node->next;
        PyBuffer_Release(&node->exported);
        delete node;
    }
}

void finish(id<MTLCommandBuffer> cmd, View *borrow=nullptr) {
    auto pin=borrow?std::make_unique<SubmittedInput>():nullptr;
    @try {
        [cmd commit];
        if(pin) pin->commit_returned=true;
        ReleaseGIL released;
        [cmd waitUntilCompleted];
        if (cmd.status<MTLCommandBufferStatusCompleted) {
            [NSException raise:NSInternalInconsistencyException format:@"Ridge command ended before terminal status"];
        }
    } @catch(NSException *exception) {
        if(pin && !can_release_input(cmd,pin->commit_returned)) {
            pin->exported=borrow->b;
            borrow->b.obj=nullptr;
            pin->cmd=cmd;
            pin->next=outstanding;
            outstanding=pin.release();
        }
        @throw exception;
    }
    if (cmd.status!=MTLCommandBufferStatusCompleted) {
        throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: "Ridge Metal command failed");
    }
}

void groups(Encoder e,Pipe p,size_t nx,size_t ny,size_t threads) {
    if (!p || p.maxTotalThreadsPerThreadgroup<threads) throw Unavailable{};
    [e setComputePipelineState:p];
    [e dispatchThreadgroups:MTLSizeMake(nx,ny,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
}

void bind(Encoder e,Buf b,NSUInteger i,NSUInteger offset=0) {
    [e setBuffer:b offset:offset atIndex:i];
}
template<class T> void constant(Encoder e,const T &v,NSUInteger i) {
    [e setBytes:&v length:sizeof(v) atIndex:i];
}

// Repeated large designs spend appreciable time committing new GPU pages.
// Retain one private scratch allocation only after repeated requests of equal
// size. Volatile pages can be discarded by macOS at any time; the next pack
// overwrites every element before a shader can read it.
struct DesignCache {
    std::mutex lock;
    Buf slot=nil;
    size_t requested=0;
    Buf take(id<MTLDevice> dev,size_t bytes,bool &reusable) {
        std::lock_guard<std::mutex> guard(lock);
        reusable=bytes==requested && bytes<=std::min<NSUInteger>(1ull<<30,dev.recommendedMaxWorkingSetSize/8);
        requested=bytes;
        Buf old=slot;
        slot=nil;
        if(old && old.length==bytes && old.device==dev) {
            @try {
                [old setPurgeableState:MTLPurgeableStateNonVolatile];
                return old;
            } @catch(NSException*) { }
        }
        return nil;
    }
    void put(Buf b) noexcept {
        std::lock_guard<std::mutex> guard(lock);
        if(b.length!=requested || slot) return;
        @try {
            [b setPurgeableState:MTLPurgeableStateVolatile];
            slot=b;
        } @catch(NSException*) { }
    }
};
DesignCache design_cache;

struct Session {
    std::shared_ptr<Library> lib;
    uint32_t n,d,side,depth,threads,blocks;
    bool dual;
    float alpha;
    Pipe hvp,product,update,init,reduction=nil;
    Buf design,diag,inv,parts,x,r,p,hp,meta,chunks=nil;
    Buf basis=nil, projection=nil, preconditioned=nil;

    Pipe project=nil, apply_sketch=nil, direction=nil, step=nil;
    uint32_t rank=0;
    std::mutex lock;
    bool reusable=false,finished=false;
    ~Session() { if(reusable && finished) design_cache.put(design); }
    Session(std::shared_ptr<Library> library,uint32_t n_,uint32_t d_,bool dual_,float alpha_,
            bool sketched=false,bool compressed=false,bool proximal=false)
      : lib(std::move(library)),n(n_),d(d_),side(dual_?n:d),depth(dual_?d:n),dual(dual_),alpha(alpha_) {
        uint32_t width=512;
        while (width<side) width*=2;
        threads=width<=4096 ? 128 : 256;
        const uint32_t rows=width<=1024 ? 16 : (width<=4096 ? 32 : 64);
        blocks=(depth+rows-1)/rows;
        NSString *hvp_name=sketched ? @"ridge_sketch_hvp_%u" : (compressed ? @"ridge_hvp_i16_%u" : @"ridge_hvp_%u");
        hvp=lib->pipeline([NSString stringWithFormat:hvp_name,width]);
        if (!proximal) {
            product=lib->pipeline(@"ridge_product");
            update=lib->pipeline(@"ridge_update");
            init=lib->pipeline(@"ridge_init");
        }
        auto dev=lib->dev;
        size_t bytes=compressed ? size_t(n)*d*2+size_t(depth)*((side+31)/32)*sizeof(float)
                                : size_t(n)*d*(sketched?2:4);
        design=design_cache.take(dev,bytes,reusable);
        if(!design) design=buffer(dev,bytes);
        diag=buffer(dev,side*4); inv=buffer(dev,side*4);
        parts=buffer(dev,size_t(blocks)*side*4);
        // A serial sum over thousands of panel partials underutilizes the GPU
        // when the system has only a few hundred coordinates.
        if(blocks>=128) {
            reduction=lib->pipeline(@"ridge_reduce_chunks");
            chunks=buffer(dev,size_t((blocks+31)/32)*side*4);
        }
        x=buffer(dev,side*4,true);
        if (!proximal) {
            meta=buffer(dev,16,true); r=buffer(dev,side*4);
        }
        p=buffer(dev,side*4);
        if (!proximal) hp=buffer(dev,side*4);
    }
    void configure_sketch(uint32_t count) {
        rank = count;
        project = lib->pipeline(@"ridge_sketch_project");
        apply_sketch = lib->pipeline(@"ridge_sketch_apply");
        direction = lib->pipeline(@"ridge_sketch_direction");
        step = lib->pipeline(@"ridge_sketch_step");
        basis = buffer(lib->dev,size_t(rank)*side*sizeof(float),true);
        projection = buffer(lib->dev, rank * sizeof(float));
        preconditioned = buffer(lib->dev, side * sizeof(float));
    }
    Buf gram_columns(Encoder e, Buf columns) {
        auto gather = lib->pipeline(@"ridge_sketch_gather");
        auto cross_product = lib->pipeline(@"ridge_sketch_cross");
        auto reduce = lib->pipeline(@"ridge_sketch_cross_sum");
        // Sample groups of eight consecutive rows for the 8x8 matrix tile.
        uint32_t stride = std::max(1u, n / 4096);
        uint32_t sample = (n / stride) / 8 * 8;
        uint32_t panels = (sample + 511) / 512;
        const uint32_t shape[] = {sample, side, rank, stride};
        const uint32_t flat[] = {side * rank, panels};
        auto landmarks = buffer(lib->dev, size_t(sample) * rank * sizeof(uint16_t));
        auto partial = buffer(lib->dev, size_t(panels) * side * rank * sizeof(float));
        auto cross = buffer(lib->dev, size_t(side) * rank * sizeof(float), true);
        bind(e,design,0); bind(e,columns,1); bind(e,landmarks,2); constant(e,shape,3);
        groups(e,gather,(size_t(sample)*rank+255)/256,1,256);
        bind(e,design,0); bind(e,landmarks,1); bind(e,partial,2); constant(e,shape,3);
        if (cross_product.maxTotalThreadsPerThreadgroup<128) throw Unsupported{};
        [e setComputePipelineState:cross_product];
        [e dispatchThreadgroups:MTLSizeMake(side/32,rank/32,panels)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        bind(e,partial,0); bind(e,cross,1); constant(e,flat,2);
        groups(e,reduce,(size_t(side)*rank+255)/256,1,256);
        return cross;
    }
    void sketch_direction(Encoder e, bool first) {
        bind(e,basis,0); bind(e,r,1); bind(e,projection,2); constant(e,side,3);
        groups(e,project,rank,1,256);
        const uint32_t shape[] = {rank,side};
        bind(e,basis,0); bind(e,projection,1); bind(e,r,2); bind(e,preconditioned,3); constant(e,shape,4);
        groups(e,apply_sketch,(side+127)/128,1,128);
        const uint32_t cfg[] = {side,uint32_t(first)};
        bind(e,r,0); bind(e,preconditioned,1); bind(e,p,2); bind(e,meta,3); constant(e,cfg,4);
        groups(e,direction,1,1,256);
    }
    void iterations(Encoder e,Buf rhs,int steps) {
        bind(e,rhs,0);bind(e,inv,1);bind(e,diag,2);bind(e,x,3);bind(e,r,4);bind(e,p,5);bind(e,meta,6);
        constant(e,side,7); groups(e,init,1,1,256);
        if (basis) sketch_direction(e,true);
        const uint32_t dim[]={depth,side}, work[]={side,blocks}, reduced[]={side,(blocks+31)/32};
        for(int it=0;it<steps;++it) {
            bind(e,design,0);bind(e,p,1);bind(e,parts,2);constant(e,dim,3);
            groups(e,hvp,blocks,1,threads);
            if(chunks) {
                bind(e,parts,0);bind(e,chunks,1);constant(e,work,2);
                groups(e,reduction,(side+31)/32,reduced[1],256);
                bind(e,chunks,0);constant(e,reduced,3);
            } else {
                bind(e,parts,0);constant(e,work,3);
            }
            bind(e,p,1);bind(e,hp,2);constant(e,alpha,4);
            groups(e,product,(side+127)/128,1,128);
            bind(e,x,0);bind(e,r,1);bind(e,p,2);bind(e,hp,3);
            if (basis) {
                bind(e,meta,4);constant(e,side,5);
                groups(e,step,1,1,256);
                if (it + 1 < steps) sketch_direction(e,false);
            } else {
                bind(e,inv,4);bind(e,meta,5);constant(e,side,6);
                groups(e,update,1,1,256);
            }
        }
    }
    PyObject *output() const {
        PyObject *out=PyBytes_FromStringAndSize(nullptr,side*4);
        if(!out) return nullptr;
        const float *values=static_cast<const float*>(x.contents);
        const float scale=static_cast<const float*>(meta.contents)[2];
        // PyBytes storage does not promise alignment for typed stores.
        char *dst=PyBytes_AS_STRING(out);
        if(scale==1) std::memcpy(dst,values,side*4);
        else for(uint32_t j=0;j<side;++j) {
            float scaled=scale*values[j];
            std::memcpy(dst+j*4,&scaled,4);
        }
        return out;
    }
};

void destroy_session(PyObject *cap) {
    delete static_cast<Session*>(PyCapsule_GetPointer(cap,capsule_name));
}

template<class F> PyObject *metal_call(F &&fn) {
    @autoreleasepool {
        @try {
            try {return fn();}
            catch(const Unsupported &) {PyErr_Clear(); Py_RETURN_NONE;}
            catch(const Unavailable &) {Py_RETURN_NONE;}
            catch(const std::bad_alloc &) {return PyErr_NoMemory();}
            catch(const std::exception &ex) {
                PyErr_SetString(PyExc_RuntimeError,ex.what());return nullptr;
            }
        } @catch(NSException *ex) {
            PyErr_SetString(PyExc_RuntimeError,ex.reason.UTF8String ?: "Ridge Metal API failed");return nullptr;
        }
    }
}

struct HostVectors {
    Buf mean, target, weights;
};

HostVectors prepare_vectors(id<MTLDevice> dev, uint32_t n, uint32_t d, bool wide,
                            const View &mx, const View &yy, const View &my, const View &root) {
    Buf mean=buffer(dev,mx.b.obj?d*8:8,true);
    if(mx.b.obj) {
        if(wide) std::memcpy(mean.contents,mx.b.buf,d*8);
        else {
            auto *pairs=static_cast<float*>(mean.contents);
            auto *v=static_cast<const double*>(mx.b.buf);
            for(size_t j=0;j<d;++j) {
                pairs[2*j]=float(v[j]);
                pairs[2*j+1]=float(v[j]-double(pairs[2*j]));
            }
        }
    }
    const double *weights=static_cast<const double*>(root.b.buf);
    const double center=my.b.obj?*static_cast<const double*>(my.b.buf):0.;
    Buf target=buffer(dev,n*4,true),rw=buffer(dev,weights?n*4:4,true);
    auto *yf=static_cast<float*>(target.contents),*wf=static_cast<float*>(rw.contents);
    for(size_t i=0;i<n;++i) {
        const double y=yy.b.itemsize==8 ? static_cast<const double*>(yy.b.buf)[i] : static_cast<const float*>(yy.b.buf)[i];
        yf[i]=float(y-center);
        if(weights) {wf[i]=float(weights[i]);yf[i]*=wf[i];}
    }
    return {mean,target,rw};
}


// Encode the residual using the original input, then improve the initial
// coordinates before the CPU first synchronizes. Retain the two independently
// scaled float vectors and add them in binary64 when returning the solution.
void refine_system(Session &s, Encoder e, const Borrowed &input, const View &offset,
                 const View &target, const View &target_offset, int steps, double penalty) {
    auto dev=s.lib->dev;
    const uint32_t dims[]={s.n,s.d};
    const uint32_t rows=s.dual || s.d<=1024 ? 32 : 16, panels=(s.n+rows-1)/rows;
    const uint32_t shape[]={s.d,panels};
    auto mean=buffer(dev,size_t(s.d)*8,true), y=buffer(dev,size_t(s.n)*8,true);
    auto split=[](float *out, double v) {
        out[0]=float(v);
        out[1]=float(v-double(out[0]));
    };
    auto *means=static_cast<float*>(mean.contents), *targets=static_cast<float*>(y.contents);
    for(uint32_t j=0;j<s.d;++j) split(means+2*j,static_cast<const double*>(offset.b.buf)[j]);
    const double yoff=*static_cast<const double*>(target_offset.b.buf);
    for(uint32_t i=0;i<s.n;++i) split(targets+2*i,static_cast<const double*>(target.b.buf)[i]-yoff);
    auto partial=buffer(dev,size_t(panels)*s.d*8), residual=buffer(dev,s.side*4);
    if (s.dual) {
        auto coef=buffer(dev,size_t(s.d)*8);
        bind(e,input.data,0,input.offset);bind(e,s.x,1);bind(e,s.meta,2);bind(e,mean,3);bind(e,partial,4);
        constant(e,dims,5);groups(e,s.lib->pipeline(@"ridge_dual_adj"),(s.d+127)/128,panels,128);
        bind(e,partial,0);bind(e,coef,1);constant(e,shape,2);
        groups(e,s.lib->pipeline(@"ridge_dual_sum"),(s.d+127)/128,1,128);
        bind(e,input.data,0,input.offset);bind(e,coef,1);bind(e,mean,2);bind(e,y,3);
        bind(e,s.x,4);bind(e,s.meta,5);bind(e,residual,6);constant(e,dims,7);constant(e,s.alpha,8);
        groups(e,s.lib->pipeline(@"ridge_dual_fwd"),s.n,1,128);
        bind(e,residual,0);constant(e,s.n,1);
        groups(e,s.lib->pipeline(@"ridge_dual_project"),1,1,256);
    } else {
        const uint32_t threads=s.d<=1024 ? 128 : 256;
        auto gradient=s.lib->pipeline(s.d<=1024 ? @"ridge_primal_1024_128_32" : @"ridge_primal_2048_256_16");
        bind(e,input.data,0,input.offset);bind(e,mean,1);bind(e,y,2);bind(e,s.x,3);bind(e,s.meta,4);
        bind(e,partial,5);constant(e,dims,6);groups(e,gradient,panels,1,threads);
        float shift[2];split(shift,penalty);
        bind(e,partial,0);bind(e,s.x,1);bind(e,s.meta,2);bind(e,residual,3);constant(e,shape,4);constant(e,shift,5);
        groups(e,s.lib->pipeline(@"ridge_primal_collect"),(s.d+31)/32,1,256);
    }
    s.x=buffer(dev,s.side*4,true);s.meta=buffer(dev,16,true);
    s.iterations(e,residual,steps);
}

PyObject *refined_output(const Session &s, Buf first, Buf first_meta) {
    PyObject *out=PyBytes_FromStringAndSize(nullptr,s.side*8);
    if(!out) return nullptr;
    const auto *x=static_cast<const float*>(first.contents), *delta=static_cast<const float*>(s.x.contents);
    const float initial=static_cast<const float*>(first_meta.contents)[2];
    const float correction=static_cast<const float*>(s.meta.contents)[2];
    for(uint32_t j=0;j<s.side;++j) {
        // The shader used the rounded binary32 initial product in its residual.
        const double value=double(x[j]*initial)+double(delta[j]*correction);
        std::memcpy(PyBytes_AS_STRING(out)+size_t(j)*8,&value,8);
    }
    return out;
}

template<bool Refine=false, bool Primal=false>
PyObject *cg_start(PyObject*,PyObject *args) {
    PyObject *xo,*yo,*off,*yoff,*weight,*basis=Py_None;
    int dual,steps; double penalty;const char *path;
    if(!PyArg_ParseTuple(args,"OOOOOpdis|O",&xo,&yo,&off,&yoff,&weight,&dual,&penalty,&steps,&path,&basis)) return nullptr;
    return metal_call([&]() -> PyObject* {
        reap_inputs();
        View xx,yy,mx,my,root;
        xx.get(xo);
        if(xx.b.ndim!=2 || xx.b.shape[0]<=0 || xx.b.shape[1]<=0 ||
           xx.b.shape[0]>UINT32_MAX || xx.b.shape[1]>UINT32_MAX) throw Unsupported{};
        uint64_t n=xx.b.shape[0],d=xx.b.shape[1],side=dual?n:d;
        if(n*d>=UINT32_MAX || xx.b.len!=Py_ssize_t(n*d*xx.b.itemsize) ||
           side<256 || side>16384 || side%4 || (dual!=0)!=(d>n) ||
           steps<1 || steps>128 || !(penalty>=std::numeric_limits<float>::min() && penalty<=std::numeric_limits<float>::max()))
            throw Unsupported{};
        yy.vector(yo,n);
        if(off!=Py_None) mx.vector(off,d,true);
        if(yoff!=Py_None) my.vector(yoff,1,true);
        if(weight!=Py_None) root.vector(weight,n,true);
        const bool wide=xx.b.itemsize==8;
        if(Refine) {
            const bool supported=Primal ? !dual && d>=768 && d<=2048 && n>=6*d && n<=48*d && n*d<=48ull*1024*1024
                                        : dual && n>=1024 && n<=2048 && d>=3*n && d<=6*n;
            if(!supported || !wide || yy.b.itemsize!=8 || !mx.b.obj || !my.b.obj || root.b.obj || basis!=Py_None)
                throw Unsupported{};
            // Separately rounded two-word operands can lose the local spread
            // when large nearby values are subtracted. Bound the scale of
            // this offset-dependent error against the regularization length
            // before using that approximation. The regular pack subtracts
            // nearby integer significands first and handles these shifts.
            constexpr double u=0x1p-24;
            const double per_entry=2e-9*std::sqrt(penalty)/(8*std::sqrt(double(n*d)));
            const double limit=per_entry/(u*u), narrow_limit=per_entry/u;
            const auto *means=static_cast<const double*>(mx.b.buf);
            for(size_t j=0;j<d;++j) {
                const double a=std::abs(means[j]);
                // Subnormal two-word tails use the single-word conversion.
                if(!(a<=(a<0x1p-73 ? narrow_limit : limit))) throw Unsupported{};
            }
        }
        auto library_ref=library(path);
        const bool compressed=!wide && basis==Py_None && weight==Py_None &&
                              side>512 && side<=4096 && std::max(n,d)>=2*side;
        NSString *pack_name=dual ? (wide?@"ridge_cols_f64":@"ridge_cols_f32")
                                 : (wide?@"ridge_rows_f64":@"ridge_rows_f32");
        if (basis != Py_None) pack_name=wide?@"ridge_sketch_rows_f64":@"ridge_sketch_rows_f32";
        if(compressed) pack_name=dual?@"ridge_cols_i16":@"ridge_rows_i16";
        Pipe pack=library_ref->pipeline(pack_name), moments=library_ref->pipeline(@"ridge_moments");
        auto sess=std::make_unique<Session>(library_ref,uint32_t(n),uint32_t(d),bool(dual),float(penalty),
                                            basis!=Py_None,compressed);
        Buf columns=nil;
        if (basis != Py_None) {
            if (dual || n%8 || side%32 || side>4096 || n>131072 || !PyBytes_Check(basis)) throw Unsupported{};
            const Py_ssize_t bytes=PyBytes_GET_SIZE(basis);
            if (bytes<=0 || bytes>512*4 || bytes%(32*4)) throw Unsupported{};
            uint32_t rank=uint32_t(bytes/4);
            if (rank>side) throw Unsupported{};
            columns=buffer(library_ref->dev,bytes,true);
            std::memcpy(columns.contents,PyBytes_AS_STRING(basis),bytes);
            const auto* indices=static_cast<const uint32_t*>(columns.contents);
            for (uint32_t i=0;i<rank;++i) if (indices[i]>=d) throw Unsupported{};
            sess->configure_sketch(rank);
        }
        auto dev=library_ref->dev;
        auto input=input_buffer(dev,xx);
        auto [mean,target,rw]=prepare_vectors(dev,n,d,wide,mx,yy,my,root);
        uint32_t panel_count=(sess->depth+63)/64;
        Buf partial=buffer(dev,size_t(side)*panel_count*8),rhs=buffer(dev,side*4);
        id<MTLCommandBuffer> cb=[library_ref->queue commandBuffer];
        Encoder e=[cb computeCommandEncoder];
        if(!e) throw Unavailable{};
        uint32_t shape[]={uint32_t(n),uint32_t(d),uint32_t(off!=Py_None),uint32_t(weight!=Py_None)};
        bind(e,input.data,0,input.offset);bind(e,mean,1);bind(e,rw,2);bind(e,target,3);
        bind(e,sess->design,4);bind(e,partial,5);constant(e,shape,6);
        if(dual) groups(e,pack,(d+63)/64,(n+31)/32,256);
        else groups(e,pack,(d+127)/128,(n+63)/64,128);
        uint32_t cfg[]={uint32_t(side),panel_count,uint32_t(dual),0};
        bind(e,partial,0);bind(e,target,1);bind(e,rhs,2);bind(e,sess->inv,3);bind(e,sess->diag,4);
        constant(e,cfg,5);constant(e,sess->alpha,6);groups(e,moments,(side+127)/128,1,128);
        if (columns) {
            auto cross=sess->gram_columns(e,columns);
            [e endEncoding];finish(cb,input.wrapped?&xx:nullptr);
            if (!ridge_sketch_factor(static_cast<float*>(cross.contents),
                    static_cast<const uint32_t*>(columns.contents),sess->side,sess->rank,
                    sess->alpha/std::max(1u,sess->n/4096),static_cast<float*>(sess->basis.contents))) throw Unsupported{};
            cb=[library_ref->queue commandBuffer]; e=[cb computeCommandEncoder];
            if (!e) throw Unavailable{};
        }
        sess->iterations(e,rhs,steps);
        Buf first=nil, first_meta=nil;
        if(Refine) {
            first=sess->x;first_meta=sess->meta;
            refine_system(*sess,e,input,mx,yy,my,steps,penalty);
        }
        [e endEncoding];finish(cb,!columns && input.wrapped?&xx:nullptr);
        sess->finished=true;
        const float *meta=static_cast<const float*>(sess->meta.contents);
        PyObject *sol=Refine ? refined_output(*sess,first,first_meta) : sess->output();
        if(!sol) return nullptr;
        PyObject *cap=PyCapsule_New(sess.get(),capsule_name,destroy_session);
        if(!cap) {Py_DECREF(sol);return nullptr;}
        sess.release();
        return Py_BuildValue("NNdd",cap,sol,double(meta[3]),double(meta[2]));
    });
}

PyObject *cg_solve(PyObject*,PyObject *args) {
    PyObject *cap,*ro;int steps;
    if(!PyArg_ParseTuple(args,"OOi",&cap,&ro,&steps)) return nullptr;
    auto *s=static_cast<Session*>(PyCapsule_GetPointer(cap,capsule_name));
    if(!s) return nullptr;
    return metal_call([&]() -> PyObject* {
        if(steps<1 || steps>128) throw Unsupported{};
        View rhs;rhs.vector(ro,s->side);
        if(rhs.b.itemsize!=4) throw Unsupported{};
        std::unique_lock<std::mutex> owner(s->lock,std::defer_lock);
        {ReleaseGIL released;owner.lock();}
        if(!s->finished) throw std::runtime_error("Ridge session is unusable after a failed command");
        auto dev=s->lib->dev;
        Buf src=[dev newBufferWithBytes:rhs.b.buf length:s->side*4 options:MTLResourceStorageModeShared];
        if(!src) throw std::bad_alloc();
        id<MTLCommandBuffer> cb=[s->lib->queue commandBuffer];
        Encoder e=[cb computeCommandEncoder];
        if(!e) throw Unavailable{};
        s->iterations(e,src,steps);
        [e endEncoding];s->finished=false;finish(cb);s->finished=true;
        return s->output();
    });
}

PyObject *proximal_fit(PyObject*, PyObject *args) {
    PyObject *xo,*yo,*off,*yoff;
    double l1,l2,step,momentum;
    int steps,positive;
    const char *path;
    if (!PyArg_ParseTuple(args,"OOOOddddips",&xo,&yo,&off,&yoff,&l1,&l2,&step,&momentum,
                          &steps,&positive,&path)) return nullptr;
    return metal_call([&]() -> PyObject* {
        reap_inputs();
        View xx,yy,mx,my,root;
        xx.get(xo);
        if (xx.b.ndim!=2 || xx.b.shape[0]<16384 || xx.b.shape[0]>131072
                || xx.b.shape[1]<384 || xx.b.shape[1]>1024 || xx.b.shape[1]%4
                || xx.b.shape[0]<16*xx.b.shape[1]) throw Unsupported{};
        const uint32_t n=uint32_t(xx.b.shape[0]), d=uint32_t(xx.b.shape[1]);
        if (xx.b.len!=Py_ssize_t(n)*d*xx.b.itemsize || steps<1 || steps>32
                || !(l1>=std::numeric_limits<float>::min() && l1<=std::numeric_limits<float>::max())
                || !(l2>=0. && l2<=std::numeric_limits<float>::max())
                || !(step>0. && step<=1.) || !(momentum>=0. && momentum<1.)) throw Unsupported{};
        yy.vector(yo,n);
        if (off!=Py_None) mx.vector(off,d,true);
        if (yoff!=Py_None) my.vector(yoff,1,true);
        auto lib=library(path);
        auto dev=lib->dev;
        const bool wide=xx.b.itemsize==8;
        auto pack=lib->pipeline(wide?@"ridge_rows_f64":@"ridge_rows_f32");
        auto moments=lib->pipeline(@"ridge_moments");
        auto prox=lib->pipeline(@"ridge_proximal_step");
        Session session(lib,n,d,false,float(l2),false,false,true);
        Borrowed input=input_buffer(dev,xx);
        auto [mean,target,weights]=prepare_vectors(dev,n,d,wide,mx,yy,my,root);
        const uint32_t rows=(n+63)/64;
        auto partial=buffer(dev,size_t(rows)*d*8),rhs=buffer(dev,d*4);
        id<MTLCommandBuffer> command=[lib->queue commandBuffer];
        Encoder e=[command computeCommandEncoder];
        if (!e) throw Unavailable{};
        const uint32_t layout[]={n,d,uint32_t(off!=Py_None),0}, moment_shape[]={d,rows,0,0};
        bind(e,input.data,0,input.offset);bind(e,mean,1);bind(e,weights,2);bind(e,target,3);
        bind(e,session.design,4);bind(e,partial,5);constant(e,layout,6);
        groups(e,pack,(d+127)/128,rows,128);
        bind(e,partial,0);bind(e,target,1);bind(e,rhs,2);bind(e,session.inv,3);bind(e,session.diag,4);
        constant(e,moment_shape,5);constant(e,session.alpha,6);
        groups(e,moments,(d+127)/128,1,128);
        const uint32_t shape[]={n,d}, panels[]={d,session.blocks};
        const uint32_t reduced=(session.blocks+31)/32;
        const float settings[]={float(l1),float(l2),float(step),float(momentum)};
        for (int i=0; i<steps; ++i) {
            if (i) {
                bind(e,session.design,0);bind(e,session.p,1);bind(e,session.parts,2);constant(e,shape,3);
                groups(e,session.hvp,session.blocks,1,session.threads);
                bind(e,session.parts,0);bind(e,session.chunks,1);constant(e,panels,2);
                groups(e,session.reduction,(d+31)/32,reduced,256);
            }
            const uint32_t iteration[]={d,i?reduced:0u,uint32_t(!i),uint32_t(positive)};
            bind(e,session.chunks,0);bind(e,rhs,1);bind(e,session.inv,2);
            bind(e,session.x,3);bind(e,session.p,4);constant(e,iteration,5);constant(e,settings,6);
            groups(e,prox,(d+127)/128,1,128);
        }
        [e endEncoding];
        finish(command,input.wrapped?&xx:nullptr);
        session.finished=true;
        return PyBytes_FromStringAndSize(static_cast<const char*>(session.x.contents),d*4);
    });
}

PyObject *gram_moments(PyObject*,PyObject *args) {
    PyObject *xo,*yo,*off,*yoff,*weight;
    unsigned span;
    const char *path;
    if(!PyArg_ParseTuple(args,"OOOOOIs",&xo,&yo,&off,&yoff,&weight,&span,&path)) return nullptr;
    return metal_call([&]() -> PyObject* {
        reap_inputs();
        View xx,yy,mx,my,root;
        xx.get(xo);
        if(xx.b.ndim!=2 || xx.b.shape[0]<32768 || xx.b.shape[0]>262144 ||
           xx.b.shape[1]<128 || xx.b.shape[1]>1024 || xx.b.shape[1]%8) throw Unsupported{};
        const uint32_t n=uint32_t(xx.b.shape[0]), d=uint32_t(xx.b.shape[1]);
        if(xx.b.len!=Py_ssize_t(n)*d*xx.b.itemsize || span<16 || span%16 || span>n+15)
            throw Unsupported{};
        const uint32_t slices=(n+span-1)/span, rows=(n+63)/64, tiles=(d+63)/64;
        const size_t cells=size_t(d)*d;
        if(size_t(slices)*cells*sizeof(float) > 64ull*1024*1024) throw Unsupported{};
        yy.vector(yo,n);
        if(off!=Py_None) mx.vector(off,d,true);
        if(yoff!=Py_None) my.vector(yoff,1,true);
        if(weight!=Py_None) root.vector(weight,n,true);
        auto lib=library(path);
        const bool wide=xx.b.itemsize==8;
        Pipe collect=lib->pipeline(@"ridge_gram_collect");
        auto dev=lib->dev;
        auto input=input_buffer(dev,xx);
        // Aligned, unweighted binary32 can be centered in the Gram tile.
        // The other cases reuse the precise centering and weighting pack.
        const bool raw=!wide && weight==Py_None && input.offset%16==0;
        Pipe prep_kernel=lib->pipeline(raw?@"ridge_gram_cross":(wide?@"ridge_rows_f64":@"ridge_rows_f32"));
        Pipe product=lib->pipeline(raw?@"ridge_gram_raw":@"ridge_gram_tiles");
        auto [mean,target,rw]=prepare_vectors(dev,n,d,wide,mx,yy,my,root);
        bool reusable=false;
        const size_t bytes=size_t(n)*d*sizeof(float);
        Buf design=raw ? input.data : design_cache.take(dev,bytes,reusable);
        if(!design) design=buffer(dev,bytes);
        Buf moments=buffer(dev,size_t(rows)*d*2*sizeof(float));
        Buf partial=buffer(dev,size_t(slices)*cells*sizeof(float));
        Buf result=buffer(dev,cells*sizeof(float),true), rhs=buffer(dev,d*sizeof(float),true);
        auto cmd=[lib->queue commandBuffer];
        Encoder e=[cmd computeCommandEncoder];
        if(!e) throw Unavailable{};
        uint32_t prep[]={n,d,uint32_t(off!=Py_None),uint32_t(weight!=Py_None)};
        const uint32_t dims[]={n,d,span,uint32_t(off!=Py_None)}, reduce[]={d,slices,rows,0};
        if(raw) {
            bind(e,input.data,0,input.offset);bind(e,target,1);bind(e,mean,2);bind(e,moments,3);constant(e,dims,4);
            groups(e,prep_kernel,(d+127)/128,rows,128);
        } else {
            bind(e,input.data,0,input.offset);bind(e,mean,1);bind(e,rw,2);bind(e,target,3);
            bind(e,design,4);bind(e,moments,5);constant(e,prep,6);
            groups(e,prep_kernel,(d+127)/128,rows,128);
        }
        bind(e,design,0,raw?input.offset:0);bind(e,partial,1);constant(e,dims,2);bind(e,mean,3);
        if(product.maxTotalThreadsPerThreadgroup<128) throw Unavailable{};
        [e setComputePipelineState:product];
        [e dispatchThreadgroups:MTLSizeMake(tiles,tiles,slices) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        bind(e,partial,0);bind(e,moments,1);bind(e,result,2);bind(e,rhs,3);constant(e,reduce,4);
        groups(e,collect,(cells+127)/128,1,128);
        [e endEncoding];
        finish(cmd,input.wrapped?&xx:nullptr);
        if(reusable) design_cache.put(design);
        return Py_BuildValue("(y#y#)",result.contents,Py_ssize_t(cells*sizeof(float)),
                             rhs.contents,Py_ssize_t(d*sizeof(float)));
    });
}

// Pair the Metal prefix with disjoint Accelerate panels. Waiting on unwind
// keeps the host input alive if pipeline construction or submission fails.
struct CoordinateHostWork {
    coordinate_gram::Panels panels;
    dispatch_group_t group=dispatch_group_create();

    CoordinateHostWork(const float* data, size_t n, size_t d) : panels(data, n, d) {
        auto queue=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        for (size_t part=0; part<panels.count; ++part) {
            dispatch_group_async(group, queue, ^{ panels.multiply(&panels, part); });
        }
    }

    void wait() {
        if (dispatch_group_wait(group, DISPATCH_TIME_NOW)) {
            ReleaseGIL released;
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        }
    }
    ~CoordinateHostWork() { wait(); }
};

PyObject *coordinate_hybrid_gram(PyObject*, PyObject *args) {
    PyObject *x, *offset;
    const char *path;
    if (!PyArg_ParseTuple(args, "OOs", &x, &offset, &path)) return nullptr;
    return metal_call([&]() -> PyObject* {
        reap_inputs();
        View input, mean;
        input.get(x);
        constexpr uint32_t tile=32, span=2048;
        if (input.b.ndim!=2 || input.b.itemsize!=4 || reinterpret_cast<uintptr_t>(input.b.buf)%16)
            throw Unsupported{};
        const size_t n=input.b.shape[0], d=input.b.shape[1];
        if (!coordinate_gram::supported(n,d) || d%tile || input.b.len!=Py_ssize_t(n*d*sizeof(float)))
            throw Unsupported{};
        if (offset!=Py_None) mean.vector(offset,d,true);
        const auto *center=static_cast<const double*>(mean.b.buf);
        const auto *data=static_cast<const float*>(input.b.buf);

        // A short submission minimizes the first command's critical path.
        // Once the device is open, give it more of the multiply.
        const bool ready=dispatch_group_wait(opening_device(), DISPATCH_TIME_NOW)==0;
        const uint32_t rows=ready ? std::min<uint32_t>(16384,n/4/span*span) : 4096;
        const uint32_t slices=rows/span, tiles=uint32_t(d)/tile, count=tiles*(tiles+1)/2;
        CoordinateHostWork host(data+rows*d, n-rows, d);
        auto lib=library(path);
        auto pipe=lib->pipeline(@"ridge_coordinate_gram");
        auto borrowed=input_buffer(lib->dev,input,rows*d*sizeof(float));
        constexpr size_t tile_cells=tile*tile;
        auto partial=buffer(lib->dev,size_t(slices)*count*tile_cells*sizeof(float),true);
        auto cmd=[lib->queue commandBuffer];
        Encoder e=[cmd computeCommandEncoder];
        if (!e) throw Unavailable{};
        const uint32_t dims[]={uint32_t(d),span,count,0};
        bind(e,borrowed.data,0,borrowed.offset);bind(e,partial,1);constant(e,dims,2);
        groups(e,pipe,count,slices,128);
        [e endEncoding];
        finish(cmd,borrowed.wrapped ? &input : nullptr);
        host.wait();

        const auto *gpu=static_cast<const float*>(partial.contents);
        std::unique_ptr<double[]> result(new double[d*d]);
        size_t group=0;
        for (size_t r=0; r<tiles; ++r) for (size_t c=0; c<=r; ++c,++group) {
            for (size_t i=0; i<tile; ++i) for (size_t j=0; j<(r==c ? i+1 : tile); ++j) {
                const size_t row=r*tile+i, col=c*tile+j;
                const size_t index=group*tile_cells+i*tile+j;
                double value=host.panels.value(row,col);
                for (size_t p=0; p<slices; ++p) value+=gpu[p*count*tile_cells+index];
                value-=coordinate_gram::mean_product(center,n,row,col);
                result[row*d+col]=result[col*d+row]=value;
            }
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(result.get()), d*d*sizeof(double));
    });
}

#include "_coordinate_metal.h"

PyMethodDef methods[]={
    {"proximal_fit",proximal_fit,METH_VARARGS,"Propose penalized coefficients with a matrix-free Metal fit."},
    {"gram",gram_moments,METH_VARARGS,"Compute tall primal Gram and cross moment on Metal."},
    {"coordinate_hybrid_gram",coordinate_hybrid_gram,METH_VARARGS,"Split a float32 Gram across Metal and Accelerate."},
    {"coordinate_metal_started",coordinate_metal_started,METH_NOARGS,"Whether native device startup has begun."},
    {"coordinate_statistics_start",coordinate_statistics_start,METH_VARARGS,"Start the original-data Metal residual check."},
    {"coordinate_statistics_signal",coordinate_statistics_signal,METH_VARARGS,"Supply the fitted coefficients to the GPU."},
    {"coordinate_statistics_collect",coordinate_statistics_collect,METH_O,"Collect partial Metal residual statistics."},
    {"coordinate_statistics_cancel",coordinate_statistics_cancel,METH_O,"Unblock a discarded residual calculation."},
    {"prepare_device",prepare_device,METH_NOARGS,"Begin opening the device for a Ridge fit."},
    {"cg_start_primal_refined",cg_start<true,true>,METH_VARARGS,"Solve and refine a centered tall double system before synchronization."},
    {"cg_start_refined",cg_start<true>,METH_VARARGS,"Solve and refine a centered wide double system before synchronization."},
    {"cg_start",cg_start<false>,METH_VARARGS,"Form the Ridge design, initialize PCG and return a reusable session."},
    {"cg_solve",cg_solve,METH_VARARGS,"Solve a new right-hand side on the resident design."},
    {nullptr,nullptr,0,nullptr}
};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_ridge_metal_native",nullptr,-1,methods};
} // namespace

PyMODINIT_FUNC PyInit__ridge_metal_native() {return PyModule_Create(&module);}
