// Exact dense CART for Apple Silicon. The native buffer, GCD worker and
// exception primitives are shared with the native radius engine.
#include "_tree_builder.h"

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace {
using namespace mlx_tree;

const char* const cpu_query_capsule = "mlxlearn.tree.cpu_query";
constexpr std::uint32_t query_leaf_bit = 0x80000000u;

PyObject* host_cpu_ticks(PyObject*, PyObject*) {
#ifdef __APPLE__
    // Per-processor accounting updates between short fits. The aggregate
    // HOST_CPU_LOAD_INFO request can return a cached sample on Darwin.
    natural_t processors = 0;
    processor_info_array_t info = nullptr;
    mach_msg_type_number_t count = 0;
    const host_t host = mach_host_self();
    const auto status = host_processor_info(host, PROCESSOR_CPU_LOAD_INFO, &processors, &info, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (status != KERN_SUCCESS) Py_RETURN_NONE;

    const bool valid = processors > 0 && count / CPU_STATE_MAX == processors && count % CPU_STATE_MAX == 0;
    std::uint32_t busy = 0, idle = 0;
    if (valid) {
        for (natural_t i = 0; i < processors; ++i) {
            const auto* ticks = info + i * CPU_STATE_MAX;
            busy += static_cast<std::uint32_t>(ticks[CPU_STATE_USER]);
            busy += static_cast<std::uint32_t>(ticks[CPU_STATE_SYSTEM]);
            busy += static_cast<std::uint32_t>(ticks[CPU_STATE_NICE]);
            idle += static_cast<std::uint32_t>(ticks[CPU_STATE_IDLE]);
        }
    }
    vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(info), count * sizeof(*info));
    if (valid) return Py_BuildValue("(II)", busy, idle);
#endif
    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
// O(n) exact label encoder for bounded-span discrete integer/bool buffers
// ---------------------------------------------------------------------------

template <class T>
inline std::uint64_t udiff(T hi, T lo) noexcept {
    if constexpr (std::is_signed_v<T>) {
        return static_cast<std::uint64_t>(static_cast<std::int64_t>(hi)) -
               static_cast<std::uint64_t>(static_cast<std::int64_t>(lo));
    } else {
        return static_cast<std::uint64_t>(hi) - static_cast<std::uint64_t>(lo);
    }
}

template <class T>
inline T uadd(T lo, std::uint64_t offset) noexcept {
    if constexpr (std::is_signed_v<T>) {
        const std::uint64_t raw =
            static_cast<std::uint64_t>(static_cast<std::int64_t>(lo)) + offset;
        std::int64_t signed_val;
        std::memcpy(&signed_val, &raw, sizeof(signed_val));
        return static_cast<T>(signed_val);
    } else {
        return static_cast<T>(static_cast<std::uint64_t>(lo) + offset);
    }
}

PyObject* encode_bool_labels(const unsigned char* data, Py_ssize_t n) {
    PyObject* codes_obj = PyByteArray_FromStringAndSize(nullptr, n * Py_ssize_t(sizeof(std::int32_t)));
    if (!codes_obj) return nullptr;
    auto* codes = reinterpret_cast<std::int32_t*>(PyByteArray_AS_STRING(codes_obj));
    bool has0 = false, has1 = false;
    const int workers = std::max(1u, std::thread::hardware_concurrency());
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (data[i]) has1 = true;
        else has0 = true;
        if (has0 && has1) break;
    }
    if (has0 && has1) {
        constexpr Py_ssize_t block = 65536;
        parallel_for(std::size_t((n + block - 1) / block), workers, double(n) * 0.5,
            [&](std::size_t bi) {
                const Py_ssize_t begin = Py_ssize_t(bi) * block;
                const Py_ssize_t end = std::min(begin + block, n);
                for (Py_ssize_t i = begin; i < end; ++i) codes[i] = data[i] ? 1 : 0;
            });
    } else {
        std::memset(codes, 0, std::size_t(n) * sizeof(std::int32_t));
    }
    Py_END_ALLOW_THREADS
    unsigned char cls[2];
    int n_classes = 0;
    if (has0) cls[n_classes++] = 0;
    if (has1) cls[n_classes++] = 1;
    PyObject* cls_obj = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(cls), n_classes);
    if (!cls_obj) {
        Py_DECREF(codes_obj);
        return nullptr;
    }
    PyObject* count_obj = PyLong_FromLong(n_classes);
    if (!count_obj) {
        Py_DECREF(cls_obj);
        Py_DECREF(codes_obj);
        return nullptr;
    }
    PyObject* tup = PyTuple_New(3);
    if (!tup) {
        Py_DECREF(cls_obj);
        Py_DECREF(codes_obj);
        Py_DECREF(count_obj);
        return nullptr;
    }
    PyTuple_SET_ITEM(tup, 0, cls_obj);
    PyTuple_SET_ITEM(tup, 1, codes_obj);
    PyTuple_SET_ITEM(tup, 2, count_obj);
    return tup;
}

template <class T>
PyObject* encode_int_labels(const T* data, Py_ssize_t n) {
    const int workers = std::max(1u, std::thread::hardware_concurrency());
    T lo = data[0], hi = data[0];
    std::vector<T> classes_vec;
    std::vector<std::int32_t> lut;
    bool span_ok = true;
    std::uint64_t span = 0;
    std::exception_ptr error;

    Py_BEGIN_ALLOW_THREADS
    try {
        if constexpr (sizeof(T) == 1) {
            // Span is at most 255: skip min/max scan and mark a 256-entry presence table.
            std::array<unsigned char, 256> present{};
            if (n >= 262144 && workers > 1) {
                const int chunks = std::min(workers, int(std::min<Py_ssize_t>(64, n / 65536)));
                std::vector<std::array<unsigned char, 256>> local(
                    static_cast<std::size_t>(chunks), std::array<unsigned char, 256>{});
                parallel_for(std::size_t(chunks), workers, double(n) * 0.6, [&](std::size_t ci) {
                    const Py_ssize_t begin = Py_ssize_t(std::int64_t(ci) * n / chunks);
                    const Py_ssize_t end = Py_ssize_t(std::int64_t(ci + 1) * n / chunks);
                    auto& p = local[ci];
                    for (Py_ssize_t i = begin; i < end; ++i)
                        p[static_cast<unsigned char>(data[i])] = 1;
                });
                for (int ci = 0; ci < chunks; ++ci)
                    for (int b = 0; b < 256; ++b) present[std::size_t(b)] |= local[std::size_t(ci)][std::size_t(b)];
            } else {
                for (Py_ssize_t i = 0; i < n; ++i) present[static_cast<unsigned char>(data[i])] = 1;
            }
            lo = std::numeric_limits<T>::min();
            lut.assign(256, 0);
            classes_vec.reserve(256);
            for (int off = 0; off < 256; ++off) {
                const T val = uadd(lo, std::uint64_t(off));
                if (present[static_cast<unsigned char>(val)]) {
                    lut[std::size_t(off)] = std::int32_t(classes_vec.size());
                    classes_vec.push_back(val);
                }
            }
            span = (classes_vec.size() <= 1) ? 0u : 255u;
        } else {
            if (n >= 262144 && workers > 1) {
                const int chunks = std::min(workers, int(std::min<Py_ssize_t>(64, n / 65536)));
                std::vector<T> los(std::size_t(chunks), data[0]);
                std::vector<T> his(std::size_t(chunks), data[0]);
                parallel_for(std::size_t(chunks), workers, double(n) * 0.5, [&](std::size_t ci) {
                    const Py_ssize_t begin = Py_ssize_t(std::int64_t(ci) * n / chunks);
                    const Py_ssize_t end = Py_ssize_t(std::int64_t(ci + 1) * n / chunks);
                    T cl = data[begin], ch = cl;
                    for (Py_ssize_t i = begin + 1; i < end; ++i) {
                        const T v = data[i];
                        if (v < cl) cl = v;
                        if (v > ch) ch = v;
                    }
                    los[ci] = cl;
                    his[ci] = ch;
                });
                lo = los[0];
                hi = his[0];
                for (int ci = 1; ci < chunks; ++ci) {
                    if (los[std::size_t(ci)] < lo) lo = los[std::size_t(ci)];
                    if (his[std::size_t(ci)] > hi) hi = his[std::size_t(ci)];
                }
            } else {
                for (Py_ssize_t i = 1; i < n; ++i) {
                    const T v = data[i];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
            }
            span = udiff(hi, lo);
            const std::uint64_t limit = std::max<std::uint64_t>(4096u, std::uint64_t(n));
            if (span > limit) {
                span_ok = false;
            } else if (span == 0u) {
                classes_vec.push_back(lo);
            } else {
                const std::size_t table_len = std::size_t(span) + 1u;
                std::vector<unsigned char> present(table_len, 0u);
                if (n >= 262144 && table_len <= 4096u && workers > 1) {
                    const int chunks = std::min(workers, int(std::min<Py_ssize_t>(32, n / 65536)));
                    std::vector<unsigned char> local(std::size_t(chunks) * table_len, 0u);
                    parallel_for(std::size_t(chunks), workers, double(n) * 0.8, [&](std::size_t ci) {
                        const Py_ssize_t begin = Py_ssize_t(std::int64_t(ci) * n / chunks);
                        const Py_ssize_t end = Py_ssize_t(std::int64_t(ci + 1) * n / chunks);
                        unsigned char* p = local.data() + ci * table_len;
                        for (Py_ssize_t i = begin; i < end; ++i) p[udiff(data[i], lo)] = 1u;
                    });
                    for (int ci = 0; ci < chunks; ++ci) {
                        const unsigned char* p = local.data() + std::size_t(ci) * table_len;
                        for (std::size_t off = 0; off < table_len; ++off) present[off] |= p[off];
                    }
                } else {
                    for (Py_ssize_t i = 0; i < n; ++i) present[udiff(data[i], lo)] = 1u;
                }
                lut.resize(table_len);
                std::size_t n_cls = 0;
                for (std::size_t off = 0; off < table_len; ++off) n_cls += present[off];
                classes_vec.reserve(n_cls);
                for (std::size_t off = 0; off < table_len; ++off) {
                    if (present[off]) {
                        lut[off] = std::int32_t(classes_vec.size());
                        classes_vec.push_back(uadd(lo, std::uint64_t(off)));
                    }
                }
            }
        }
    } catch (...) { error = std::current_exception(); }
    Py_END_ALLOW_THREADS

    if (error) return raise_exception(error);
    if (!span_ok) Py_RETURN_NONE;

    if (n > PY_SSIZE_T_MAX / Py_ssize_t(sizeof(std::int32_t))) return PyErr_NoMemory();
    PyObject* codes_obj = PyByteArray_FromStringAndSize(nullptr, n * Py_ssize_t(sizeof(std::int32_t)));
    if (!codes_obj) return nullptr;
    auto* codes = reinterpret_cast<std::int32_t*>(PyByteArray_AS_STRING(codes_obj));

    Py_BEGIN_ALLOW_THREADS
    if (classes_vec.size() == 1u) {
        std::memset(codes, 0, std::size_t(n) * sizeof(std::int32_t));
    } else {
        const std::int32_t* __restrict lut_ptr = lut.data();
        constexpr Py_ssize_t block = 65536;
        parallel_for(std::size_t((n + block - 1) / block), workers, double(n) * 1.0,
            [&](std::size_t bi) {
                const Py_ssize_t begin = Py_ssize_t(bi) * block;
                const Py_ssize_t end = std::min(begin + block, n);
                for (Py_ssize_t i = begin; i < end; ++i)
                    codes[i] = lut_ptr[udiff(data[i], lo)];
            });
    }
    Py_END_ALLOW_THREADS

    const Py_ssize_t n_classes = Py_ssize_t(classes_vec.size());
    PyObject* cls_obj = PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(classes_vec.data()), n_classes * Py_ssize_t(sizeof(T)));
    if (!cls_obj) {
        Py_DECREF(codes_obj);
        return nullptr;
    }
    PyObject* count_obj = PyLong_FromSsize_t(n_classes);
    if (!count_obj) {
        Py_DECREF(cls_obj);
        Py_DECREF(codes_obj);
        return nullptr;
    }
    PyObject* tup = PyTuple_New(3);
    if (!tup) {
        Py_DECREF(cls_obj);
        Py_DECREF(codes_obj);
        Py_DECREF(count_obj);
        return nullptr;
    }
    PyTuple_SET_ITEM(tup, 0, cls_obj);
    PyTuple_SET_ITEM(tup, 1, codes_obj);
    PyTuple_SET_ITEM(tup, 2, count_obj);
    return tup;
}

PyObject* encode_labels(PyObject*, PyObject* y_obj) {
    Py_buffer view{};
    if (PyObject_GetBuffer(y_obj, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) {
        PyErr_Clear();
        Py_RETURN_NONE;
    }
    struct Release {
        Py_buffer* v;
        ~Release() { PyBuffer_Release(v); }
    } guard{&view};

    if (!view.format || view.ndim != 1 || !view.shape || view.shape[0] < 0 ||
        view.shape[0] > INT32_MAX || view.itemsize <= 0 ||
        (view.itemsize != 1 && view.itemsize != 2 && view.itemsize != 4 && view.itemsize != 8) ||
        !PyBuffer_IsContiguous(&view, 'C') ||
        (view.len > 0 && (!view.buf ||
         (reinterpret_cast<std::uintptr_t>(view.buf) % std::uintptr_t(view.itemsize)) != 0)) ||
        view.len != view.shape[0] * view.itemsize) {
        Py_RETURN_NONE;
    }

    const char* fmt = view.format;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    if (*fmt == '@' || *fmt == '=' || *fmt == '>') ++fmt;
#else
    if (*fmt == '@' || *fmt == '=' || *fmt == '<') ++fmt;
#endif
    if (fmt[0] == '\0' || fmt[1] != '\0') Py_RETURN_NONE;

    const char code = fmt[0];
    const Py_ssize_t sz = view.itemsize;
    enum class Kind { none, b, i8, i16, i32, i64, u8, u16, u32, u64 };
    Kind kind = Kind::none;
    if (code == '?' && sz == 1) kind = Kind::b;
    else if (code == 'b' && sz == 1) kind = Kind::i8;
    else if (code == 'h' && sz == 2) kind = Kind::i16;
    else if ((code == 'i' || code == 'l' || code == 'n') && sz == 4) kind = Kind::i32;
    else if ((code == 'q' || code == 'l' || code == 'n') && sz == 8) kind = Kind::i64;
    else if (code == 'B' && sz == 1) kind = Kind::u8;
    else if (code == 'H' && sz == 2) kind = Kind::u16;
    else if ((code == 'I' || code == 'L' || code == 'N') && sz == 4) kind = Kind::u32;
    else if ((code == 'Q' || code == 'L' || code == 'N') && sz == 8) kind = Kind::u64;
    if (kind == Kind::none) Py_RETURN_NONE;

    const Py_ssize_t n = view.shape[0];
    if (n == 0) {
        PyObject* cls = PyBytes_FromStringAndSize("", 0);
        PyObject* codes = PyByteArray_FromStringAndSize("", 0);
        PyObject* cnt = PyLong_FromLong(0);
        if (!cls || !codes || !cnt) {
            Py_XDECREF(cls);
            Py_XDECREF(codes);
            Py_XDECREF(cnt);
            return nullptr;
        }
        PyObject* tup = PyTuple_New(3);
        if (!tup) {
            Py_DECREF(cls);
            Py_DECREF(codes);
            Py_DECREF(cnt);
            return nullptr;
        }
        PyTuple_SET_ITEM(tup, 0, cls);
        PyTuple_SET_ITEM(tup, 1, codes);
        PyTuple_SET_ITEM(tup, 2, cnt);
        return tup;
    }

    switch (kind) {
        case Kind::b:   return encode_bool_labels(static_cast<const unsigned char*>(view.buf), n);
        case Kind::i8:  return encode_int_labels(static_cast<const std::int8_t*>(view.buf), n);
        case Kind::i16: return encode_int_labels(static_cast<const std::int16_t*>(view.buf), n);
        case Kind::i32: return encode_int_labels(static_cast<const std::int32_t*>(view.buf), n);
        case Kind::i64: return encode_int_labels(static_cast<const std::int64_t*>(view.buf), n);
        case Kind::u8:  return encode_int_labels(static_cast<const std::uint8_t*>(view.buf), n);
        case Kind::u16: return encode_int_labels(static_cast<const std::uint16_t*>(view.buf), n);
        case Kind::u32: return encode_int_labels(static_cast<const std::uint32_t*>(view.buf), n);
        case Kind::u64: return encode_int_labels(static_cast<const std::uint64_t*>(view.buf), n);
        case Kind::none: break;
    }
    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
// Training entry point
// ---------------------------------------------------------------------------

PyObject* fit(PyObject*, PyObject* args) {
    PyObject *x_obj, *y_obj;
    int classes, max_depth, min_split, min_leaf;
    unsigned seed;
    double min_decrease;
    if (!PyArg_ParseTuple(args, "OOiiiiId", &x_obj, &y_obj, &classes, &max_depth, &min_split,
                          &min_leaf, &seed, &min_decrease)) return nullptr;
    Buffer x, y;
    if (!get_buffer(x_obj, x, false, "X", DType::f32, 2) ||
        !get_buffer(y_obj, y, false, "y", DType::i32, 1)) return nullptr;
    if (x.dim(0) <= 0 || x.dim(0) > INT_MAX || x.dim(1) <= 0 || x.dim(1) > INT_MAX ||
        y.dim(0) != x.dim(0) || classes < 1 || classes > x.dim(0) || max_depth < 0 ||
        min_split < 2 || min_leaf < 1 || !(min_decrease >= 0.)) {
        PyErr_SetString(PyExc_ValueError, "invalid tree dimensions or split controls");
        return nullptr;
    }
    std::unique_ptr<Builder> model;
    std::exception_ptr error;
    Py_BEGIN_ALLOW_THREADS
    try {
        model = std::make_unique<Builder>(x.data<const float>(), y.data<const Index>(),
            int(x.dim(0)), int(x.dim(1)), classes, max_depth, min_split, min_leaf, seed, min_decrease);
        model->run();
    } catch (...) { error = std::current_exception(); }
    Py_END_ALLOW_THREADS
    if (error) return raise_exception(error);
    return Py_BuildValue("y#y#i", reinterpret_cast<const char*>(model->nodes.data()),
                         Py_ssize_t(model->nodes.size() * sizeof(Node)),
                         reinterpret_cast<const char*>(model->counts.data()),
                         Py_ssize_t(model->counts.size() * sizeof(Index)), model->depth);
}

// ---------------------------------------------------------------------------
// Compact BFS query plan (16-byte QueryNodes, separate f32 and f64 tables)
// ---------------------------------------------------------------------------

struct alignas(16) QueryNode32 {
    std::uint32_t column;  // bit 31 = leaf; low 31 bits = raw leaf node id or feature index
    std::uint32_t child;   // bit 31 = nan_goes_right (left.samples <= right.samples); low 31 bits = left BFS idx
    union {
        float threshold;
        unsigned char inline_payload[8];
    };
};

struct alignas(16) QueryNode64 {
    std::uint32_t column;
    std::uint32_t child;
    union {
        double cutoff;
        unsigned char inline_payload[8];
    };
};

static_assert(sizeof(QueryNode32) == 16 && sizeof(QueryNode64) == 16);

struct CpuQueryPlan {
    std::vector<QueryNode32> nodes32;
    std::vector<QueryNode64> nodes64;
    std::size_t node_count = 0;
    std::uint32_t features = 0;
    std::uint32_t width = 0;
    bool inline_ok = false;
    PyObject* payload_obj = nullptr;  // Owned ref to immutable PyBytes for O(1) identity check
};

void destroy_cpu_plan(PyObject* capsule) {
    auto* plan = static_cast<CpuQueryPlan*>(PyCapsule_GetPointer(capsule, cpu_query_capsule));
    if (!plan) {
        PyErr_Clear();
        return;
    }
    Py_XDECREF(plan->payload_obj);
    delete plan;
}

inline Node load_node(const char* bytes, Index id) {
    Node node;
    std::memcpy(&node, bytes + std::size_t(id) * sizeof(Node), sizeof(Node));
    return node;
}

void build_cpu_plan(CpuQueryPlan& plan, const char* bytes, std::size_t count, const char* payload) {
    plan.node_count = count;
    plan.nodes32.resize(count);
    plan.nodes64.resize(count);
    std::vector<std::uint32_t> ids;
    ids.reserve(count);
    ids.push_back(0u);
    std::vector<unsigned char> seen(count, 0u);
    seen[0] = 1u;

    for (std::size_t i = 0; i < ids.size(); ++i) {
        const std::uint32_t id = ids[i];
        const Node p = load_node(bytes, Index(id));
        if (p.left == -1) {
            if (p.right != -1) throw InputError("invalid leaf");
            QueryNode32 n32{};
            QueryNode64 n64{};
            n32.column = n64.column = query_leaf_bit | id;
            if (plan.inline_ok) {
                std::memcpy(n32.inline_payload, payload + std::size_t(id) * plan.width, plan.width);
                std::memcpy(n64.inline_payload, n32.inline_payload, plan.width);
            }
            plan.nodes32[i] = n32;
            plan.nodes64[i] = n64;
            continue;
        }
        if (p.left <= int(id) || p.right <= int(id) || std::size_t(p.left) >= count ||
            std::size_t(p.right) >= count || p.left == p.right ||
            seen[std::size_t(p.left)] || seen[std::size_t(p.right)] ||
            p.feature < 0 || std::uint32_t(p.feature) >= plan.features ||
            !std::isfinite(p.threshold) || std::abs(p.threshold) > std::numeric_limits<float>::max()) {
            throw InputError("invalid tree node");
        }
        seen[std::size_t(p.left)] = seen[std::size_t(p.right)] = 1u;
        const std::uint32_t nan_right =
            (load_node(bytes, p.left).samples <= load_node(bytes, p.right).samples) ? query_leaf_bit : 0u;
        const std::uint32_t child_slot = std::uint32_t(ids.size()) | nan_right;
        ids.push_back(std::uint32_t(p.left));
        ids.push_back(std::uint32_t(p.right));

        float f = float(p.threshold);
        if (double(f) > p.threshold) f = std::nextafter(f, -INFINITY);
        QueryNode32 n32{};
        n32.column = std::uint32_t(p.feature);
        n32.child = child_slot;
        n32.threshold = f;
        plan.nodes32[i] = n32;

        // Largest binary64 coordinate whose nearest-even float32 conversion
        // still belongs to the left child (exact match with _tree_metal_query.mm).
        const float upper = std::nextafter(f, INFINITY);
        double cutoff = std::isinf(upper) ? (std::ldexp(1., 128) - std::ldexp(1., 103))
                                           : (double(f) + double(upper)) * .5;
        std::uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        if (bits & 1u) cutoff = std::nextafter(cutoff, -INFINITY);
        QueryNode64 n64{};
        n64.column = std::uint32_t(p.feature);
        n64.child = child_slot;
        n64.cutoff = cutoff;
        plan.nodes64[i] = n64;
    }
    if (ids.size() != count) throw InputError("unreachable tree nodes");
}

PyObject* prepare_query(PyObject*, PyObject* args) {
    PyObject *packed, *payload;
    int features;
    if (!PyArg_ParseTuple(args, "SOi", &packed, &payload, &features)) return nullptr;
    const Py_ssize_t bytes = PyBytes_GET_SIZE(packed);
    const std::size_t count = std::size_t(bytes) / sizeof(Node);
    if (!count || count > std::size_t(INT32_MAX) || (bytes % Py_ssize_t(sizeof(Node))) != 0 ||
        features <= 0 ||
        (payload != Py_None && (!PyBytes_Check(payload) || PyBytes_GET_SIZE(payload) <= 0 ||
            (std::size_t(PyBytes_GET_SIZE(payload)) % count) != 0 ||
            std::size_t(PyBytes_GET_SIZE(payload)) / count > UINT32_MAX))) {
        PyErr_SetString(PyExc_ValueError, "invalid packed tree, label payload or feature count");
        return nullptr;
    }
    std::unique_ptr<CpuQueryPlan> plan;
    std::exception_ptr error;
    const char* packed_ptr = PyBytes_AS_STRING(packed);
    const char* payload_ptr = (payload != Py_None) ? PyBytes_AS_STRING(payload) : nullptr;
    const std::uint32_t width = (payload != Py_None)
        ? std::uint32_t(std::size_t(PyBytes_GET_SIZE(payload)) / count)
        : 0u;
    Py_BEGIN_ALLOW_THREADS
    try {
        plan = std::make_unique<CpuQueryPlan>();
        plan->features = std::uint32_t(features);
        plan->width = width;
        plan->inline_ok = (width > 0u && width <= 8u);
        build_cpu_plan(*plan, packed_ptr, count, payload_ptr);
    } catch (...) { error = std::current_exception(); }
    Py_END_ALLOW_THREADS
    if (error) return raise_exception(error);
    if (payload != Py_None && plan->inline_ok) {
        Py_INCREF(payload);
        plan->payload_obj = payload;
    }
    PyObject* capsule = PyCapsule_New(plan.get(), cpu_query_capsule, destroy_cpu_plan);
    if (!capsule) {
        Py_XDECREF(plan->payload_obj);
        plan->payload_obj = nullptr;
        return nullptr;
    }
    plan.release();
    return capsule;
}

inline void check_links(const Node& node, Index id, Py_ssize_t nodes, Py_ssize_t features) {
    if (node.left != -1 && (node.left <= id || node.right <= id ||
        node.left >= nodes || node.right >= nodes || node.feature < 0 || node.feature >= features))
        throw InputError("invalid tree node");
}

// Validate all coordinates in a worker's row block, including features which
// the tree never reads. Convert doubles before testing the exponent so the
// overflow boundary is exactly that of the model's float32 coordinate space.
template <class T>
bool finite_coordinates(const T* values, std::size_t size) {
    std::size_t pos = 0;
#if defined(__aarch64__)
    uint32x4_t largest = vdupq_n_u32(0);
    const uint32x4_t magnitude = vdupq_n_u32(0x7fffffffU);
    if constexpr (std::is_same_v<T, float>) {
        uint32x4_t group[4]{};
        for (; size - pos >= 16; pos += 16) {
            for (int k = 0; k < 4; ++k) {
                uint32x4_t v = vreinterpretq_u32_f32(vld1q_f32(values + pos + 4 * k));
                group[k] = vmaxq_u32(group[k], vandq_u32(v, magnitude));
            }
        }
        largest = vmaxq_u32(vmaxq_u32(group[0], group[1]), vmaxq_u32(group[2], group[3]));
    } else {
        uint32x4_t group[2]{};
        for (; size - pos >= 8; pos += 8) {
            float32x4_t v0 = vcombine_f32(vcvt_f32_f64(vld1q_f64(values + pos)),
                                          vcvt_f32_f64(vld1q_f64(values + pos + 2)));
            float32x4_t v1 = vcombine_f32(vcvt_f32_f64(vld1q_f64(values + pos + 4)),
                                          vcvt_f32_f64(vld1q_f64(values + pos + 6)));
            group[0] = vmaxq_u32(group[0], vandq_u32(vreinterpretq_u32_f32(v0), magnitude));
            group[1] = vmaxq_u32(group[1], vandq_u32(vreinterpretq_u32_f32(v1), magnitude));
        }
        largest = vmaxq_u32(group[0], group[1]);
    }
    for (; size - pos >= 4; pos += 4) {
        float32x4_t v;
        if constexpr (std::is_same_v<T, float>) {
            v = vld1q_f32(values + pos);
        } else {
            v = vcombine_f32(vcvt_f32_f64(vld1q_f64(values + pos)),
                             vcvt_f32_f64(vld1q_f64(values + pos + 2)));
        }
        largest = vmaxq_u32(largest, vandq_u32(vreinterpretq_u32_f32(v), magnitude));
    }
    if (vmaxvq_u32(largest) >= 0x7f800000U) return false;
#endif
    for (; pos < size; ++pos)
        if (!std::isfinite(static_cast<float>(values[pos]))) return false;
    return true;
}

struct QueryOutput {
    const char* payload;
    char* output;
    std::size_t width;

    void write(std::size_t row, Index leaf) const {
        char* dst = output + row * width;
        if (!payload) {
            const Py_ssize_t id = leaf;
            std::memcpy(dst, &id, sizeof(id));
        } else {
            const char* src = payload + std::size_t(leaf) * width;
            if (width == 8) std::memcpy(dst, src, 8);
            else if (width == 4) std::memcpy(dst, src, 4);
            else if (width == 1) *dst = *src;
            else if (width == 2) std::memcpy(dst, src, 2);
            else std::memcpy(dst, src, width);
        }
    }
};

template <class QNode, int FixedWidth>
inline void write_plan_leaf(const QueryOutput& out, std::size_t row, const QNode& leaf) noexcept {
    if constexpr (FixedWidth == 0) {
        const Py_ssize_t id = Py_ssize_t(leaf.column & 0x7fffffffu);
        std::memcpy(out.output + row * sizeof(Py_ssize_t), &id, sizeof(Py_ssize_t));
    } else if constexpr (FixedWidth > 0) {
        std::memcpy(out.output + row * std::size_t(FixedWidth), leaf.inline_payload,
                    std::size_t(FixedWidth));
    } else if constexpr (FixedWidth == -2) {
        std::memcpy(out.output + row * out.width, leaf.inline_payload, out.width);
    } else {
        const Index id = Index(leaf.column & 0x7fffffffu);
        out.write(row, id);
    }
}

template <class T, class QNode, bool check_finite, int FixedWidth>
bool traverse_plan_impl(const T* __restrict data, Py_ssize_t rows, Py_ssize_t features,
                        const QNode* __restrict qnodes, const QueryOutput& output) {
    constexpr int block = 256;
    const int workers = int(std::min<Py_ssize_t>(
        std::max(1u, std::thread::hardware_concurrency()), (rows + 2047) / 2048));
    std::atomic<bool> valid{true};
    parallel_for(std::size_t((rows + block - 1) / block), workers,
                 double(rows) * (24. + (check_finite ? .15 * double(features) : 0.)),
                 [&](std::size_t chunk) {
        const Py_ssize_t begin = Py_ssize_t(chunk) * block;
        const Py_ssize_t end = std::min<Py_ssize_t>(begin + block, rows);
        if constexpr (check_finite) {
            if (!finite_coordinates(data + begin * features, std::size_t((end - begin) * features))) {
                valid.store(false, std::memory_order_relaxed);
                return;
            }
        }
        auto step = [](const QNode& n, const T* row) noexcept -> std::uint32_t {
            const T v = row[n.column];
            T thr;
            if constexpr (std::is_same_v<T, float>) thr = n.threshold;
            else thr = n.cutoff;
            std::uint32_t go_right;
            if constexpr (check_finite) {
                go_right = std::uint32_t(v > thr);
            } else {
                go_right = std::isnan(v) ? (n.child >> 31) : std::uint32_t(v > thr);
            }
            return (n.child & 0x7fffffffu) + go_right;
        };

        Py_ssize_t start_row = begin;
        constexpr int lanes = 8;
        for (; end - start_row >= lanes; start_row += lanes) {
            std::uint32_t ids[lanes]{};
            const T* rptrs[lanes];
            for (int k = 0; k < lanes; ++k) rptrs[k] = data + (start_row + k) * features;
            while (true) {
                QNode batch[lanes];
                std::uint32_t any_leaf = 0u;
                for (int k = 0; k < lanes; ++k) {
                    batch[k] = qnodes[ids[k]];
                    any_leaf |= batch[k].column;
                }
                if (any_leaf & query_leaf_bit) break;
                for (int k = 0; k < lanes; ++k) ids[k] = step(batch[k], rptrs[k]);
            }
            for (int k = 0; k < lanes; ++k) {
                QNode n = qnodes[ids[k]];
                while (!(n.column & query_leaf_bit)) n = qnodes[step(n, rptrs[k])];
                write_plan_leaf<QNode, FixedWidth>(output, std::size_t(start_row + k), n);
            }
        }
        for (Py_ssize_t i = start_row; i < end; ++i) {
            const T* row = data + i * features;
            QNode n = qnodes[0];
            while (!(n.column & query_leaf_bit)) n = qnodes[step(n, row)];
            write_plan_leaf<QNode, FixedWidth>(output, std::size_t(i), n);
        }
    });
    return valid.load(std::memory_order_relaxed);
}

template <class T, class QNode, bool check_finite>
bool traverse_plan(const T* data, Py_ssize_t rows, Py_ssize_t features,
                   const QNode* qnodes, const QueryOutput& output, bool use_inline) {
    if (!output.payload)
        return traverse_plan_impl<T, QNode, check_finite, 0>(data, rows, features, qnodes, output);
    if (use_inline) {
        switch (output.width) {
            case 1: return traverse_plan_impl<T, QNode, check_finite, 1>(data, rows, features, qnodes, output);
            case 2: return traverse_plan_impl<T, QNode, check_finite, 2>(data, rows, features, qnodes, output);
            case 4: return traverse_plan_impl<T, QNode, check_finite, 4>(data, rows, features, qnodes, output);
            case 8: return traverse_plan_impl<T, QNode, check_finite, 8>(data, rows, features, qnodes, output);
            default: return traverse_plan_impl<T, QNode, check_finite, -2>(data, rows, features, qnodes, output);
        }
    }
    return traverse_plan_impl<T, QNode, check_finite, -1>(data, rows, features, qnodes, output);
}

template <class T, bool check_tree, bool check_finite>
bool traverse(const T* data, Py_ssize_t rows, Py_ssize_t features,
              const char* bytes, Py_ssize_t nodes, const QueryOutput& output) {
    constexpr int block = 256;
    // A few thousand rows per worker amortizes GCD scheduling on small batches.
    const int workers = int(std::min<Py_ssize_t>(
        std::max(1u, std::thread::hardware_concurrency()), (rows + 2047) / 2048));
    std::atomic<bool> valid{true};
    parallel_for(std::size_t((rows + block - 1) / block), workers,
                 double(rows) * (32. + (check_finite ? .15 * double(features) : 0.)),
                 [&](std::size_t chunk) {
        const Py_ssize_t begin = Py_ssize_t(chunk) * block;
        const Py_ssize_t end = std::min<Py_ssize_t>(begin + block, rows);
        if constexpr (check_finite) {
            if (!finite_coordinates(data + begin * features, std::size_t((end - begin) * features))) {
                valid.store(false, std::memory_order_relaxed);
                return;
            }
        }
        auto next_node = [&](Index id, const Node& node, Py_ssize_t row) {
            if constexpr (check_tree) check_links(node, id, nodes, features);
            const float v = static_cast<float>(data[row * features + node.feature]);
            if constexpr (!check_finite) {
                if (__builtin_expect(std::isnan(v), 0)) {
                    return load_node(bytes, node.left).samples > load_node(bytes, node.right).samples
                        ? node.left : node.right;
                }
            }
            return v <= node.threshold ? node.left : node.right;
        };
        Py_ssize_t start_row = begin;
        // Load independent paths together to overlap dependent feature and
        // node reads for both checked and unchecked traversal.
        constexpr int lanes = 8;
        for (; end - start_row >= lanes; start_row += lanes) {
            Index ids[lanes]{};
            while (true) {
                Node batch[lanes];
                Index live = 0;
                for (int k = 0; k < lanes; ++k) {
                    batch[k] = load_node(bytes, ids[k]);
                    live |= batch[k].left;
                }
                if (live < 0) break;
                for (int k = 0; k < lanes; ++k)
                    ids[k] = next_node(ids[k], batch[k], start_row + k);
            }
            for (int k = 0; k < lanes; ++k) {
                Index id = ids[k];
                Node node = load_node(bytes, id);
                while (node.left != -1) {
                    id = next_node(id, node, start_row + k);
                    node = load_node(bytes, id);
                }
                output.write(std::size_t(start_row + k), id);
            }
        }
        for (Py_ssize_t i = start_row; i < end; ++i) {
            Index id = 0;
            while (true) {
                const Node node = load_node(bytes, id);
                if (node.left == -1) break;
                id = next_node(id, node, i);
            }
            output.write(std::size_t(i), id);
        }
    });
    return valid.load(std::memory_order_relaxed);
}

template <class T, bool finite>
bool query_blocks(const T* data, Py_ssize_t rows, Py_ssize_t features,
                  const char* bytes, Py_ssize_t nodes, const QueryOutput& output) {
    // A forward link can never introduce a cycle. Check the whole immutable
    // tree once when cheaper than rechecking links on every traversal.
    if (rows >= 64 && nodes <= 2 * rows) {
        for (Index i = 0; i < nodes; ++i) check_links(load_node(bytes, i), i, nodes, features);
        return traverse<T, false, finite>(data, rows, features, bytes, nodes, output);
    }
    return traverse<T, true, finite>(data, rows, features, bytes, nodes, output);
}

PyObject* tree_query(PyObject* x_obj, PyObject* tree, PyObject* payload,
                     bool check_finite, bool doubles, bool writable_result,
                     PyObject* plan_obj = Py_None) {
    Buffer x;
    if (!get_buffer(x_obj, x, false, "X", doubles ? DType::f64 : DType::f32, 2)) return nullptr;
    const Py_ssize_t rows = x.dim(0), features = x.dim(1);
    const Py_ssize_t length = PyBytes_GET_SIZE(tree);
    const char* bytes = PyBytes_AS_STRING(tree);
    const Py_ssize_t nodes = length / Py_ssize_t(sizeof(Node));
    if (nodes == 0 || nodes > INT_MAX || (length % Py_ssize_t(sizeof(Node))) != 0 || features <= 0) {
        PyErr_SetString(PyExc_ValueError, "invalid tree or feature count");
        return nullptr;
    }
    const CpuQueryPlan* plan = nullptr;
    if (plan_obj && plan_obj != Py_None) {
        plan = static_cast<const CpuQueryPlan*>(PyCapsule_GetPointer(plan_obj, cpu_query_capsule));
        if (!plan) return nullptr;
        if (plan->node_count != std::size_t(nodes) || plan->features != std::uint32_t(features)) {
            PyErr_SetString(PyExc_ValueError, "CPU query plan does not match tree or feature count");
            return nullptr;
        }
    }
    const char* values = nullptr;
    Py_ssize_t width = sizeof(Py_ssize_t);
    if (payload != Py_None) {
        if (!PyBytes_Check(payload) || PyBytes_GET_SIZE(payload) == 0 ||
            (PyBytes_GET_SIZE(payload) % nodes) != 0) {
            PyErr_SetString(PyExc_ValueError, "expected one fixed-size payload per node");
            return nullptr;
        }
        values = PyBytes_AS_STRING(payload);
        width = PyBytes_GET_SIZE(payload) / nodes;
    }
    if (rows > PY_SSIZE_T_MAX / width) return PyErr_NoMemory();
    PyObject* result = writable_result ? PyByteArray_FromStringAndSize(nullptr, rows * width)
                                       : PyBytes_FromStringAndSize(nullptr, rows * width);
    if (!result) return nullptr;
    QueryOutput out{values, writable_result ? PyByteArray_AS_STRING(result) : PyBytes_AS_STRING(result),
                    std::size_t(width)};
    const bool use_inline = plan && plan->inline_ok && payload != Py_None &&
                            payload == plan->payload_obj &&
                            std::size_t(width) == std::size_t(plan->width);
    std::exception_ptr error;
    bool valid = true;
    Py_BEGIN_ALLOW_THREADS
    try {
        if (plan) {
            if (doubles) {
                const double* data = x.data<const double>();
                const QueryNode64* qn = plan->nodes64.data();
                valid = check_finite
                    ? traverse_plan<double, QueryNode64, true>(data, rows, features, qn, out, use_inline)
                    : traverse_plan<double, QueryNode64, false>(data, rows, features, qn, out, use_inline);
            } else {
                const float* data = x.data<const float>();
                const QueryNode32* qn = plan->nodes32.data();
                valid = check_finite
                    ? traverse_plan<float, QueryNode32, true>(data, rows, features, qn, out, use_inline)
                    : traverse_plan<float, QueryNode32, false>(data, rows, features, qn, out, use_inline);
            }
        } else if (doubles) {
            const double* data = x.data<const double>();
            valid = check_finite ? query_blocks<double, true>(data, rows, features, bytes, nodes, out)
                                 : query_blocks<double, false>(data, rows, features, bytes, nodes, out);
        } else {
            const float* data = x.data<const float>();
            valid = check_finite ? query_blocks<float, true>(data, rows, features, bytes, nodes, out)
                                 : query_blocks<float, false>(data, rows, features, bytes, nodes, out);
        }
    } catch (...) { error = std::current_exception(); }
    Py_END_ALLOW_THREADS
    if (error) { Py_DECREF(result); return raise_exception(error); }
    if (!valid) { Py_DECREF(result); Py_RETURN_NONE; }
    return result;
}

PyObject* apply(PyObject*, PyObject* args) {
    PyObject *x_obj, *tree;
    if (!PyArg_ParseTuple(args, "OS", &x_obj, &tree)) return nullptr;
    return tree_query(x_obj, tree, Py_None, false, false, false);
}

PyObject* predict(PyObject*, PyObject* args) {
    PyObject *x_obj, *tree, *payload, *plan_obj = Py_None;
    int check_finite = 1, doubles = 0;
    if (!PyArg_ParseTuple(args, "OSO|ppO", &x_obj, &tree, &payload, &check_finite, &doubles, &plan_obj))
        return nullptr;
    return tree_query(x_obj, tree, payload, check_finite, doubles, true, plan_obj);
}

PyMethodDef methods[] = {
    {"host_cpu_ticks", host_cpu_ticks, METH_NOARGS, "Return host (busy, idle) ticks modulo 2**32, or None."},
    {"encode_labels", encode_labels, METH_O, "Encode bounded-span 1D integer/bool labels into (classes_bytes, codes_bytearray, n_classes), or None."},
    {"prepare_query", prepare_query, METH_VARARGS, "Validate and pack a BFS-ordered 16-byte CPU query plan capsule."},
    {"fit", fit, METH_VARARGS, "Build a presorted, single-output dense Gini tree."},
    {"predict", predict, METH_VARARGS, "Validate coordinates, traverse and emit per-leaf payloads."},
    {"apply", apply, METH_VARARGS, "Return the terminal node index for each row."},
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_tree_cpu_native", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__tree_cpu_native() { return PyModule_Create(&module); }
