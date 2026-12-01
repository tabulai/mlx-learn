// Precompiled Metal primitives for matrix-free single-target Ridge.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "_ridge_pipeline.h"
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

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
              (b.itemsize == 8 && std::strcmp(b.format,"d")==0)) ||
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

struct Library {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLBinaryArchive> archive;
    NSMutableDictionary<NSString*,id<MTLComputePipelineState>> *pipelines;
    Pipe pipeline(NSString *name) {
        // Pipeline construction and cache access take place under the GIL.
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

std::shared_ptr<Library> library(const char *path) {
    static std::string key;
    static std::shared_ptr<Library> cached;
    if (cached && key==path) return cached;
    auto result=std::make_shared<Library>();
    result->dev=MTLCreateSystemDefaultDevice();
    if (!result->dev || !result->dev.hasUnifiedMemory) throw Unavailable{};
    NSString *name=[NSString stringWithUTF8String:path];
    if (!name) throw Unavailable{};
    NSURL *url=[NSURL fileURLWithPath:name];
    result->lib=[result->dev newLibraryWithURL:url error:nil];
    result->queue=[result->dev newCommandQueue];
    if (!result->lib || !result->queue) throw Unavailable{};
    // A wheel may contain machine code for this GPU family and OS target.
    // Other driver versions can still create the pipelines from portable AIR.
    result->archive=ridgeArchive(result->dev,url);
    result->pipelines=[[NSMutableDictionary alloc] init];
    key=path; cached=result;
    return result;
}

Buf buffer(id<MTLDevice> dev,size_t bytes,bool shared=false) {
    if (!bytes || bytes > dev.maxBufferLength) throw Unavailable{};
    Buf out=[dev newBufferWithLength:bytes options:shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
    if (!out) throw std::bad_alloc();
    return out;
}

struct Borrowed { Buf data=nil; NSUInteger offset=0; bool wrapped=false; };

Borrowed input_buffer(id<MTLDevice> dev,const View &input) {
    const uintptr_t addr=reinterpret_cast<uintptr_t>(input.b.buf);
    const size_t bytes=input.b.len, page=getpagesize();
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
    std::mutex lock;
    bool reusable=false,finished=false;
    ~Session() { if(reusable && finished) design_cache.put(design); }
    Session(std::shared_ptr<Library> library,uint32_t n_,uint32_t d_,bool dual_,float alpha_)
      : lib(std::move(library)),n(n_),d(d_),side(dual_?n:d),depth(dual_?d:n),dual(dual_),alpha(alpha_) {
        uint32_t width=512;
        while (width<side) width*=2;
        threads=width<=4096 ? 128 : 256;
        const uint32_t rows=width<=1024 ? 16 : (width<=4096 ? 32 : 64);
        blocks=(depth+rows-1)/rows;
        hvp=lib->pipeline([NSString stringWithFormat:@"ridge_hvp_%u",width]);
        product=lib->pipeline(@"ridge_product");
        update=lib->pipeline(@"ridge_update");
        init=lib->pipeline(@"ridge_init");
        auto dev=lib->dev;
        size_t bytes=size_t(n)*d*4;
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
        x=buffer(dev,side*4,true); meta=buffer(dev,16,true);
        r=buffer(dev,side*4); p=buffer(dev,side*4); hp=buffer(dev,side*4);
    }
    void iterations(Encoder e,Buf rhs,int steps) {
        bind(e,rhs,0);bind(e,inv,1);bind(e,diag,2);bind(e,x,3);bind(e,r,4);bind(e,p,5);bind(e,meta,6);
        constant(e,side,7); groups(e,init,1,1,256);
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
            bind(e,x,0);bind(e,r,1);bind(e,p,2);bind(e,hp,3);bind(e,inv,4);bind(e,meta,5);constant(e,side,6);
            groups(e,update,1,1,256);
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

PyObject *cg_start(PyObject*,PyObject *args) {
    PyObject *xo,*yo,*off,*yoff,*weight;
    int dual,steps; double penalty;const char *path;
    if(!PyArg_ParseTuple(args,"OOOOOpdis",&xo,&yo,&off,&yoff,&weight,&dual,&penalty,&steps,&path)) return nullptr;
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
        auto library_ref=library(path);
        const bool wide=xx.b.itemsize==8;
        NSString *pack_name=dual ? (wide?@"ridge_cols_f64":@"ridge_cols_f32")
                                 : (wide?@"ridge_rows_f64":@"ridge_rows_f32");
        Pipe pack=library_ref->pipeline(pack_name), moments=library_ref->pipeline(@"ridge_moments");
        auto sess=std::make_unique<Session>(library_ref,uint32_t(n),uint32_t(d),bool(dual),float(penalty));
        auto dev=library_ref->dev;
        auto input=input_buffer(dev,xx);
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
        sess->iterations(e,rhs,steps);
        [e endEncoding];finish(cb,input.wrapped?&xx:nullptr);
        sess->finished=true;
        const float *meta=static_cast<const float*>(sess->meta.contents);
        PyObject *sol=sess->output();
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

PyMethodDef methods[]={
    {"cg_start",cg_start,METH_VARARGS,"Form the Ridge design, initialize PCG and return a reusable session."},
    {"cg_solve",cg_solve,METH_VARARGS,"Solve a new right-hand side on the resident design."},
    {nullptr,nullptr,0,nullptr}
};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_ridge_metal_native",nullptr,-1,methods};
} // namespace

PyMODINIT_FUNC PyInit__ridge_metal_native() {return PyModule_Create(&module);}
