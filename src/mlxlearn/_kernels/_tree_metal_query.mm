// Exact CART traversal on shared Apple Silicon memory.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "_radius_common.h"
#include <cerrno>
#include <string>
#include <unistd.h>

#ifdef MLX_TREE_QUERY_EMBEDDED_LIBRARY
#include "_tree_query_metallib.h"
#endif

namespace {
using mlx_radius::Buffer;
using mlx_radius::DType;
using mlx_radius::get_buffer;

const char* const capsule_name = "mlxlearn.tree.metal_query";
constexpr uint32_t leaf_bit = 0x80000000u;
struct Packed {
    int32_t left, right, feature, samples;
    double threshold, impurity;
};
static_assert(sizeof(Packed) == 32);

struct QueryNode {
    uint32_t column, child, lo, hi;
};
struct Params {
    uint32_t rows, cols, width, checked, align;
};

const char* shader = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct QueryNode { uint column, child, lo, hi; };
struct Params { uint rows, cols, width, checked, align; };

inline uint ordered(uint v) {
    if ((v << 1) == 0) v = 0; // -0 compares equal to +0
    return v ^ ((v >> 31) ? 0xffffffffu : 0x80000000u);
}
inline ulong ordered(ulong v) {
    if ((v << 1) == 0) v = 0;
    return v ^ ((v >> 63) ? ~0ul : (1ul << 63));
}
inline bool invalid(uint v) { return (v & 0x7fffffffu) >= 0x7f800000u; }
inline bool invalid(ulong v) {
    // First binary64 magnitude that rounds to infinity in binary32.
    return (v & 0x7ffffffffffffffful) >= 0x47effffff0000000ul;
}
inline bool check_finite(device const uint* x, ulong start, ulong count, uint align, uint lane, uint lanes) {
    bool bad = false;
    ulong head = min(ulong((4u - ((align + uint(start)) & 3u)) & 3u), count);
    for (ulong i = lane; i < head; i += lanes) bad |= invalid(x[start + i]);
    ulong vecs = (count - head) >> 2;
    device const uint4* vx = reinterpret_cast<device const uint4*>(x + start + head);
    uint4 mx(0u);
    for (ulong slot = lane; slot < vecs; slot += lanes) mx = max(mx, vx[slot] & 0x7fffffffu);
    bad |= any(mx >= 0x7f800000u);
    for (ulong i = head + (vecs << 2) + lane; i < count; i += lanes) bad |= invalid(x[start + i]);
    return bad;
}
inline bool check_finite(device const ulong* x, ulong start, ulong count, uint align, uint lane, uint lanes) {
    bool bad = false;
    ulong head = min(ulong((2u - ((align + uint(start)) & 1u)) & 1u), count);
    for (ulong i = lane; i < head; i += lanes) bad |= invalid(x[start + i]);
    ulong vecs = (count - head) >> 1;
    device const ulong2* vx = reinterpret_cast<device const ulong2*>(x + start + head);
    ulong2 mx(0ul);
    for (ulong slot = lane; slot < vecs; slot += lanes) mx = max(mx, vx[slot] & 0x7ffffffffffffffful);
    bad |= any(mx >= 0x47effffff0000000ul);
    for (ulong i = head + (vecs << 1) + lane; i < count; i += lanes) bad |= invalid(x[start + i]);
    return bad;
}
inline bool nanbits(uint v) { return (v & 0x7fffffffu) > 0x7f800000u; }
inline bool nanbits(ulong v) { return (v & 0x7ffffffffffffffful) > 0x7ff0000000000000ul; }
inline bool right_of(uint v, QueryNode n) { return ordered(v) > n.lo; }
inline bool right_of(ulong v, QueryNode n) { return ordered(v) > ((ulong(n.hi) << 32) | n.lo); }

template <typename T>
inline void query(device const T* x, device const QueryNode* nodes, device const uchar* labels,
                  device uchar* out, device atomic_uint* error, constant Params& p,
                  uint group, uint lane, uint lanes) {
    uint base = group * lanes;
    if (p.checked) {
        // Adjacent lanes load adjacent coordinates, including unused features.
        ulong start = ulong(base) * p.cols;
        ulong count = ulong(min(lanes, p.rows - base)) * p.cols;
        bool bad = check_finite(x, start, count, p.align, lane, lanes);
        if (simd_any(bad) && simd_is_first()) atomic_store_explicit(error, 1u, memory_order_relaxed);
    }
    uint row = base + lane;
    if (row >= p.rows) return;
    device const T* obs = x + ulong(row) * p.cols;
    QueryNode n = nodes[0];
    while (!(n.column & 0x80000000u)) {
        T v = obs[n.column];
        bool go_right = right_of(v, n);
        if (!p.checked && nanbits(v)) go_right = (n.child >> 31) != 0;
        n = nodes[(n.child & 0x7fffffffu) + uint(go_right)];
    }
    uint id = n.column & 0x7fffffffu;
    switch (p.width) {
        case 0: reinterpret_cast<device ulong*>(out)[row] = id; break;
        case 1: out[row] = uchar(n.lo); break;
        case 2: reinterpret_cast<device ushort*>(out)[row] = ushort(n.lo); break;
        case 4: reinterpret_cast<device uint*>(out)[row] = n.lo; break;
        case 8: reinterpret_cast<device uint2*>(out)[row] = uint2(n.lo,n.hi); break;
        default:
            for (uint k=0; k<p.width; ++k) out[ulong(row)*p.width+k] = labels[ulong(id)*p.width+k];
    }
}
#define QUERY(NAME,T) kernel void NAME(device const T* x [[buffer(0)]], \
    device const QueryNode* nodes [[buffer(1)]], device const uchar* labels [[buffer(2)]], \
    device uchar* out [[buffer(3)]], device atomic_uint* error [[buffer(4)]], \
    constant Params& p [[buffer(5)]], uint group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_threadgroup]], uint lanes [[threads_per_threadgroup]]) \
    { query(x,nodes,labels,out,error,p,group,lane,lanes); }
QUERY(tree_f32,uint)
QUERY(tree_f64,ulong)
)MSL";

struct Engine {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipelines[2];
    Engine() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) throw std::runtime_error("no default Metal device");
        queue = [device newCommandQueue];
        if (!queue) throw std::runtime_error("Metal tree query pipeline initialization failed");
        NSError* error = nil;
        id<MTLLibrary> lib = nil;
#ifdef MLX_TREE_QUERY_EMBEDDED_LIBRARY
        const std::size_t lib_size = sizeof(tree_query_metallib) - 1;
        lib = [device newLibraryWithData:
            dispatch_data_create(tree_query_metallib, lib_size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT)
            error:nullptr];
        id<MTLBinaryArchive> archive = nil;
        std::string archive_path;
        struct UnlinkGuard {
            std::string* path;
            ~UnlinkGuard() {
                if (path && !path->empty()) unlink(path->c_str());
            }
        } unlink_guard{&archive_path};
        // MTLBinaryArchiveDescriptor only accepts a file URL. When the embedded
        // library is a universal metal-lipo archive (not plain single-slice MTLB
        // AIR), materialize it briefly so Metal loads the precompiled GPU slice.
        if (lib && lib_size >= 4 && std::memcmp(tree_query_metallib, "MTLB", 4) != 0) {
            if (NSString* tmp_dir = NSTemporaryDirectory()) {
                std::string tmpl(tmp_dir.fileSystemRepresentation);
                if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
                tmpl += "mlx_tree_query_XXXXXX.metallib";
                const int fd = mkstemps(tmpl.data(), 9);
                if (fd >= 0) {
                    archive_path = tmpl;
                    std::size_t written = 0;
                    while (written < lib_size) {
                        const ssize_t n = write(fd, tree_query_metallib + written, lib_size - written);
                        if (n <= 0) {
                            if (n < 0 && errno == EINTR) continue;
                            break;
                        }
                        written += std::size_t(n);
                    }
                    if (close(fd) == 0 && written == lib_size) {
                        MTLBinaryArchiveDescriptor* desc = [MTLBinaryArchiveDescriptor new];
                        desc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];
                        archive = [device newBinaryArchiveWithDescriptor:desc error:nil];
                    }
                }
            }
        }
#endif
        if (!lib) {
            lib = [device newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                       options:nil error:&error];
        }
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String ?: "Metal shader compilation failed");
        for (int i = 0; i < 2; ++i) {
            id<MTLFunction> fn = [lib newFunctionWithName:i == 0 ? @"tree_f32" : @"tree_f64"];
            if (!fn) throw std::runtime_error("Metal tree query pipeline initialization failed");
#ifdef MLX_TREE_QUERY_EMBEDDED_LIBRARY
            if (archive) {
                MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
                desc.computeFunction = fn;
                desc.binaryArchives = @[archive];
                pipelines[i] = [device newComputePipelineStateWithDescriptor:desc
                                                                     options:MTLPipelineOptionNone
                                                                  reflection:nil
                                                                       error:nil];
            }
#endif
            if (!pipelines[i]) {
                pipelines[i] = [device newComputePipelineStateWithFunction:fn error:&error];
            }
            if (!pipelines[i]) throw std::runtime_error("Metal tree query pipeline initialization failed");
        }
    }
};

Engine& engine() {
    static Engine instance;
    return instance;
}

struct Plan {
    id<MTLBuffer> nodes[2];
    id<MTLBuffer> labels;
    uint32_t features = 0, width = 0;
};

uint32_t key32(float value) {
    uint32_t b = 0;
    if (value != 0) std::memcpy(&b, &value, sizeof(b));
    return b ^ ((b >> 31) ? UINT32_MAX : 0x80000000u);
}
uint64_t key64(double value) {
    uint64_t b = 0;
    if (value != 0) std::memcpy(&b, &value, sizeof(b));
    return b ^ ((b >> 63) ? UINT64_MAX : (uint64_t(1) << 63));
}

void make_plan(Plan& plan, const char* nodes, std::size_t count, const char* payload) {
    Engine& e = engine();
    const std::size_t size = count * sizeof(QueryNode);
    for (auto& buffer : plan.nodes) {
        buffer = [e.device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!buffer) throw std::bad_alloc();
    }
    if (plan.width > 8 || (plan.width != 0 && (plan.width & (plan.width - 1)))) {
        plan.labels = [e.device newBufferWithBytes:payload length:count * plan.width options:MTLResourceStorageModeShared];
        if (!plan.labels) throw std::bad_alloc();
    }
    auto load = [&](std::size_t id) {
        Packed p;
        std::memcpy(&p, nodes + id*sizeof(Packed), sizeof(p));
        return p;
    };
    std::vector<uint32_t> ids{0};
    std::vector<bool> seen(count);
    seen[0] = true;
    ids.reserve(count);
    auto* n32 = static_cast<QueryNode*>(plan.nodes[0].contents);
    auto* n64 = static_cast<QueryNode*>(plan.nodes[1].contents);
    for (std::size_t i=0; i<ids.size(); ++i) {
        const uint32_t id = ids[i];
        const Packed p = load(id);
        QueryNode n{};
        if (p.left == -1) {
            if (p.right != -1) throw mlx_radius::InputError("invalid leaf");
            n.column = leaf_bit | id;
            if (plan.width && plan.width <= 8)
                std::memcpy(reinterpret_cast<char*>(&n) + offsetof(QueryNode, lo),
                            payload + std::size_t(id)*plan.width, plan.width);
            n32[i] = n64[i] = n;
            continue;
        }
        if (p.left <= int(id) || p.right <= int(id) || std::size_t(p.left) >= count ||
            std::size_t(p.right) >= count || p.left == p.right || seen[p.left] || seen[p.right] ||
            p.feature < 0 || uint32_t(p.feature) >= plan.features ||
            !std::isfinite(p.threshold) || std::abs(p.threshold) > std::numeric_limits<float>::max())
            throw mlx_radius::InputError("invalid tree node");
        seen[p.left] = seen[p.right] = true;
        n.column = p.feature;
        n.child = uint32_t(ids.size()) | (load(p.left).samples <= load(p.right).samples ? leaf_bit : 0);
        ids.push_back(p.left);
        ids.push_back(p.right);
        float f = float(p.threshold);
        if (double(f) > p.threshold) f = std::nextafter(f, -INFINITY);
        n.lo = key32(f);
        n32[i] = n;
        // Largest binary64 coordinate whose nearest-even float32 conversion
        // still belongs to the left child. This avoids double arithmetic on GPU.
        const float upper = std::nextafter(f, INFINITY);
        double cutoff = std::isinf(upper) ? std::ldexp(1.,128) - std::ldexp(1.,103)
                                           : (double(f) + double(upper)) * .5;
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        if (bits & 1) cutoff = std::nextafter(cutoff, -INFINITY);
        const uint64_t key = key64(cutoff);
        n.lo = uint32_t(key);
        n.hi = uint32_t(key >> 32);
        n64[i] = n;
    }
    if (ids.size() != count) throw mlx_radius::InputError("unreachable tree nodes");
}

void destroy_plan(PyObject* capsule) {
    delete static_cast<Plan*>(PyCapsule_GetPointer(capsule, capsule_name));
}

PyObject* prepare(PyObject*, PyObject* args) {
    PyObject *packed, *payload;
    int features;
    if (!PyArg_ParseTuple(args, "SOi", &packed, &payload, &features)) return nullptr;
    const Py_ssize_t bytes = PyBytes_GET_SIZE(packed);
    const std::size_t count = bytes / sizeof(Packed);
    if (!count || count > INT32_MAX || bytes % sizeof(Packed) || features <= 0 ||
        (payload != Py_None && (!PyBytes_Check(payload) || PyBytes_GET_SIZE(payload) <= 0 ||
            std::size_t(PyBytes_GET_SIZE(payload)) % count || std::size_t(PyBytes_GET_SIZE(payload)) / count > UINT32_MAX))) {
        PyErr_SetString(PyExc_ValueError, "invalid packed tree, label payload or feature count");
        return nullptr;
    }
    @autoreleasepool {
        std::unique_ptr<Plan> plan;
        try {
            plan = std::make_unique<Plan>();
            plan->features = features;
            const char* labels = nullptr;
            if (payload != Py_None) {
                labels = PyBytes_AS_STRING(payload);
                plan->width = uint32_t(std::size_t(PyBytes_GET_SIZE(payload))/count);
            }
            make_plan(*plan, PyBytes_AS_STRING(packed), count, labels);
        } catch (...) { return mlx_radius::raise_exception(std::current_exception()); }
        PyObject* result = PyCapsule_New(plan.get(), capsule_name, destroy_plan);
        if (result) plan.release();
        return result;
    }
}

// Metal's shared-memory alias must be page-aligned. The kernel accesses only
// the original, exported byte interval; the Python buffer lives until completion.
id<MTLBuffer> borrow_buffer(id<MTLDevice> dev, void* ptr, std::size_t size, NSUInteger& offset) {
    const std::size_t page = std::size_t(getpagesize());
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    offset = address % page;
    const std::size_t length = (size + offset + page - 1) / page * page;
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:reinterpret_cast<void*>(address-offset)
                         length:length options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) {
        offset = 0;
        b = [dev newBufferWithBytes:ptr length:size options:MTLResourceStorageModeShared];
    }
    if (!b) throw std::bad_alloc();
    return b;
}

// Small bounded free-list for shared output buffers. A buffer is only returned
// here once Python releases the last reference to its Output exporter.
struct OutputPool {
    static constexpr std::size_t max_buffers = 4;
    static constexpr std::size_t max_total_bytes = 16u * 1024u * 1024u;

    std::mutex mu;
    std::vector<id<MTLBuffer>> free_list;
    std::size_t total_bytes = 0;

    OutputPool() { free_list.reserve(max_buffers); }

    id<MTLBuffer> acquire(id<MTLDevice> device, std::size_t needed) {
        {
            std::lock_guard<std::mutex> lock(mu);
            std::size_t best = free_list.size();
            std::size_t best_len = 0;
            for (std::size_t i = 0; i < free_list.size(); ++i) {
                const std::size_t len = std::size_t(free_list[i].length);
                if (len >= needed && (needed > SIZE_MAX / 2 || len <= needed * 2)) {
                    if (best == free_list.size() || len <= best_len) {
                        best = i;
                        best_len = len;
                    }
                }
            }
            if (best < free_list.size()) {
                id<MTLBuffer> buf = free_list[best];
                free_list.erase(free_list.begin() + std::ptrdiff_t(best));
                total_bytes -= best_len;
                return buf;
            }
        }
        id<MTLBuffer> buf = [device newBufferWithLength:needed options:MTLResourceStorageModeShared];
        if (!buf) throw std::bad_alloc();
        return buf;
    }

    void release(id<MTLBuffer> buf) noexcept {
        if (!buf) return;
        const std::size_t len = std::size_t(buf.length);
        if (len == 0 || len > max_total_bytes) return;
        id<MTLBuffer> evicted[max_buffers];
        std::size_t evicted_count = 0;
        {
            std::lock_guard<std::mutex> lock(mu);
            while (!free_list.empty() &&
                   (free_list.size() >= max_buffers || total_bytes + len > max_total_bytes)) {
                total_bytes -= std::size_t(free_list.front().length);
                evicted[evicted_count++] = free_list.front();
                free_list.erase(free_list.begin());
            }
            free_list.push_back(buf);
            total_bytes += len;
        }
    }
};

OutputPool& output_pool() {
    // Heap-allocate without destroying so shutdown GC releasing lingering NumPy
    // views cannot touch a destroyed mutex or vector.
    static auto* pool = new OutputPool();
    return *pool;
}

// Export shared Metal storage through the buffer protocol. NumPy holds a
// reference to the exporter until the result and all its views are released.
struct Output {
    PyObject_HEAD
    void* owner;
    char* data;
    Py_ssize_t length;
};
void destroy_output(PyObject* obj) {
    auto* o = reinterpret_cast<Output*>(obj);
    if (o->owner) {
        @autoreleasepool {
            id<MTLBuffer> buf = CFBridgingRelease(o->owner);
            o->owner = nullptr;
            output_pool().release(buf);
        }
    }
    Py_TYPE(obj)->tp_free(obj);
}
int get_output(PyObject* obj, Py_buffer* view, int flags) {
    auto* o = reinterpret_cast<Output*>(obj);
    return PyBuffer_FillInfo(view, obj, o->data, o->length, 0, flags);
}
PyBufferProcs buffer_api{get_output, nullptr};
PyTypeObject output_type = {PyVarObject_HEAD_INIT(nullptr, 0)};

bool run(const Plan& plan, Buffer& x, bool labels, bool finite, bool doubles, id<MTLBuffer> __strong& out) {
    Engine& e = engine();
    const uint32_t rows = uint32_t(x.dim(0));
    const uint32_t width = labels ? plan.width : 0;
    const std::size_t result_size = std::size_t(rows) * (width ? width : sizeof(Py_ssize_t));
    NSUInteger offset;
    id<MTLBuffer> input = borrow_buffer(e.device, x.view.buf, std::size_t(x.view.len), offset);
    out = output_pool().acquire(e.device, 16 + result_size);
    *static_cast<uint32_t*>(out.contents) = 0;
    id<MTLCommandBuffer> command = [e.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    if (!encoder) throw std::runtime_error("could not encode Metal tree query");
    [encoder setComputePipelineState:e.pipelines[doubles]];
    [encoder setBuffer:input offset:offset atIndex:0];
    [encoder setBuffer:plan.nodes[doubles] offset:0 atIndex:1];
    [encoder setBuffer:plan.labels ?: plan.nodes[doubles] offset:0 atIndex:2];
    [encoder setBuffer:out offset:16 atIndex:3];
    [encoder setBuffer:out offset:0 atIndex:4];
    const uint32_t align = uint32_t((offset & 15u) / (doubles ? 8u : 4u));
    const Params params{rows, plan.features, width, uint32_t(finite), align};
    [encoder setBytes:&params length:sizeof(params) atIndex:5];
    constexpr unsigned threads = 128;
    [encoder dispatchThreadgroups:MTLSizeMake((std::size_t(rows)+threads-1)/threads,1,1)
            threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusError)
        throw std::runtime_error(command.error.localizedDescription.UTF8String ?: "Metal tree query failed");
    if (*static_cast<uint32_t*>(out.contents)) return false;
    return true;
}

PyObject* predict(PyObject*, PyObject* args) {
    PyObject *capsule, *x_obj;
    int labels, finite, doubles;
    if (!PyArg_ParseTuple(args, "OOppp", &capsule, &x_obj, &labels, &finite, &doubles)) return nullptr;
    Plan* plan = static_cast<Plan*>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!plan) return nullptr;
    Buffer x;
    if (!get_buffer(x_obj, x, false, "X", doubles ? DType::f64 : DType::f32, 2)) return nullptr;
    const Py_ssize_t width = labels ? plan->width : sizeof(Py_ssize_t);
    if (x.dim(0) <= 0 || x.dim(0) > UINT32_MAX || x.dim(1) != plan->features ||
        !width || x.dim(0) > (PY_SSIZE_T_MAX-16)/width) {
        PyErr_SetString(PyExc_ValueError, "invalid Metal query shape or payload");
        return nullptr;
    }
    id<MTLBuffer> out = nil;
    std::exception_ptr error;
    bool valid = false;
    Py_BEGIN_ALLOW_THREADS
    @autoreleasepool {
        try { valid = run(*plan, x, labels, finite, doubles, out); }
        catch (...) { error = std::current_exception(); }
    }
    Py_END_ALLOW_THREADS
    if (error) return mlx_radius::raise_exception(error);
    if (!valid) Py_RETURN_NONE;
    auto* obj = PyObject_New(Output, &output_type);
    if (!obj) return nullptr;
    obj->owner = (void*)CFBridgingRetain(out);
    obj->data = static_cast<char*>(out.contents) + 16;
    obj->length = x.dim(0) * width;
    PyObject* view = PyMemoryView_FromObject(reinterpret_cast<PyObject*>(obj));
    Py_DECREF(obj);
    return view;
}
PyMethodDef methods[] = {
    {"prepare", prepare, METH_VARARGS, "Validate and upload the compact GPU tree."},
    {"predict", predict, METH_VARARGS, "Validate coordinates, traverse, and emit leaf indices or labels on Metal."},
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_tree_metal_query", nullptr, -1, methods};
} // namespace

PyMODINIT_FUNC PyInit__tree_metal_query() {
    output_type.tp_name = "mlxlearn._kernels._tree_metal_query.Buffer";
    output_type.tp_basicsize = sizeof(Output);
    output_type.tp_dealloc = destroy_output;
    output_type.tp_as_buffer = &buffer_api;
    output_type.tp_flags = Py_TPFLAGS_DEFAULT;
    if (PyType_Ready(&output_type) < 0) return nullptr;
    PyObject* created = PyModule_Create(&module);
    // The version that the load_extension call in Python expects.
    if (created && PyModule_AddIntConstant(created, "INTERFACE", 2) < 0) Py_CLEAR(created);
    return created;
}
