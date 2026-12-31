// Exact dense CART for Apple Silicon. The native buffer, GCD worker and
// exception primitives are shared with the native radius engine.
#include "_tree_builder.h"
#include "_tree_query.h"

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace {
using namespace mlx_tree;

const char* const cpu_query_capsule = "mlxlearn.tree.cpu_query";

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
    const int workers = mlx_radius::hardware_threads;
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
    const int workers = mlx_radius::hardware_threads;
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
                parallel_for(std::size_t(chunks), workers, double(n) * .25, [&](std::size_t ci) {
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
                // The caller may change y while the GIL is released: clamp every
                // later read so that it stays inside the table.
                const auto slot = [&](Py_ssize_t i) { return std::min(udiff(data[i], lo), span); };
                std::vector<unsigned char> present(table_len, 0u);
                if (n >= 262144 && table_len <= 4096u && workers > 1) {
                    const int chunks = std::min(workers, int(std::min<Py_ssize_t>(32, n / 65536)));
                    std::vector<unsigned char> local(std::size_t(chunks) * table_len, 0u);
                    parallel_for(std::size_t(chunks), workers, double(n) * 0.8, [&](std::size_t ci) {
                        const Py_ssize_t begin = Py_ssize_t(std::int64_t(ci) * n / chunks);
                        const Py_ssize_t end = Py_ssize_t(std::int64_t(ci + 1) * n / chunks);
                        unsigned char* p = local.data() + ci * table_len;
                        for (Py_ssize_t i = begin; i < end; ++i) p[slot(i)] = 1u;
                    });
                    for (int ci = 0; ci < chunks; ++ci) {
                        const unsigned char* p = local.data() + std::size_t(ci) * table_len;
                        for (std::size_t off = 0; off < table_len; ++off) present[off] |= p[off];
                    }
                } else {
                    for (Py_ssize_t i = 0; i < n; ++i) present[slot(i)] = 1u;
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
        parallel_for(std::size_t((n + block - 1) / block), workers, double(n) * .35,
            [&](std::size_t bi) {
                const Py_ssize_t begin = Py_ssize_t(bi) * block;
                const Py_ssize_t end = std::min(begin + block, n);
                for (Py_ssize_t i = begin; i < end; ++i)
                    codes[i] = lut_ptr[std::min(udiff(data[i], lo), span)];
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
    int any_gap = 0;  // scikit-learn 1.7 splits any two distinct float32 values
    if (!PyArg_ParseTuple(args, "OOiiiiId|p", &x_obj, &y_obj, &classes, &max_depth, &min_split,
                          &min_leaf, &seed, &min_decrease, &any_gap)) return nullptr;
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
            int(x.dim(0)), int(x.dim(1)), classes, max_depth, min_split, min_leaf, seed, min_decrease,
            any_gap ? 0.f : feature_tolerance);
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
// Queries
// ---------------------------------------------------------------------------

using mlx_query::QueryNode;
using mlx_query::load_node;

constexpr std::size_t indexed_plan_min_nodes = 8192;

// The nodes of a tree for the walk in _tree_query.h. `leaf` is the number of a leaf in the packed tree.
struct PlacedTree {
    std::unique_ptr<QueryNode[]> nodes;
    mlx_query::PathStats shape;
    bool indexed = false;
};

PlacedTree place_tree(const char* packed, std::size_t count, std::uint32_t features) {
    PlacedTree tree;
    tree.nodes.reset(new QueryNode[count]);
    mlx_query::place_nodes(packed, count, features,
        [&](std::size_t, const Node& node, std::uint32_t place, std::uint32_t child) {
            tree.nodes[place] = {mlx_query::left_threshold(node.threshold), std::uint32_t(node.feature), child,
                                 mlx_query::missing_go_right(packed, node) ? mlx_query::NAN_RIGHT : 0u};
        },
        [&](std::size_t id, std::uint32_t place) {
            tree.nodes[place] = {std::numeric_limits<float>::quiet_NaN(), 0u, place, std::uint32_t(id)};
        });
    tree.shape = mlx_query::path_stats({packed}, {count}, 1);
    return tree;
}

// A regressor's compact plan can keep the original node numbering. The
// branches then have explicit child indices, so chunks can be packed
// independently without a pass to assign new node positions.
PlacedTree index_tree(const char* packed, std::size_t count, std::uint32_t features) {
    PlacedTree tree;
    tree.nodes.reset(new QueryNode[count]);
    tree.indexed = true;
    // Prove that every node except the root has exactly one incoming edge.
    // Forward links and full coverage then imply a single rooted tree.
    std::vector<std::atomic<std::uint64_t>> parents((count + 63) / 64);
    for (auto& bits : parents) std::atomic_init(&bits, std::uint64_t(0));
    const auto claim = [&](std::uint32_t child) {
        const std::uint64_t bit = std::uint64_t(1) << (child % 64);
        return !(parents[child / 64].fetch_or(bit, std::memory_order_relaxed) & bit);
    };
    constexpr std::size_t block = 2048;
    mlx_radius::run_tasks((count + block - 1) / block, 8, [&](std::size_t task) {
        for (std::size_t i = task * block, end = std::min(i + block, count); i < end; ++i) {
            const auto id = std::uint32_t(i);
            const Node n = load_node(packed, i);
            if (n.left == -1 && n.right == -1) {
                tree.nodes[i] = {std::numeric_limits<float>::quiet_NaN(), 0u, id, id};
                continue;
            }
            if (n.left <= Index(id) || n.right <= Index(id) || std::size_t(n.left) >= count ||
                std::size_t(n.right) >= count || n.left == n.right || std::uint32_t(n.feature) >= features ||
                std::isnan(n.threshold) || n.threshold == -INFINITY ||
                (std::isfinite(n.threshold) && std::abs(n.threshold) > std::numeric_limits<float>::max()) ||
                !claim(std::uint32_t(n.left)) || !claim(std::uint32_t(n.right)))
                throw InputError("invalid tree node");
            tree.nodes[i] = {mlx_query::left_threshold(n.threshold), std::uint32_t(n.feature),
                             std::uint32_t(n.left), std::uint32_t(n.right)};
        }
    });
    for (std::size_t i = 0; i < parents.size(); ++i) {
        const std::size_t bits = std::min(std::size_t(64), count - 64 * i);
        std::uint64_t expected = UINT64_MAX >> (64 - bits);
        if (i == 0) expected &= ~std::uint64_t(1);
        if (parents[i].load(std::memory_order_relaxed) != expected) throw InputError("unreachable tree nodes");
    }
    return tree;
}

// A packed tree that is queried again and again. Placing its nodes takes about as long as sending half as many rows
// down the packed tree, so this waits until that many have come.
struct TreePlan {
    PyObject* tree = nullptr;  // bytes
    std::uint32_t features = 0;
    bool index = false;
    std::atomic<std::int64_t> rows{0};
    mlx_query::Lazy<PlacedTree> placed;

    std::size_t count() const noexcept { return std::size_t(PyBytes_GET_SIZE(tree)) / sizeof(Node); }
    const char* packed() const noexcept { return PyBytes_AS_STRING(tree); }
    // The placed nodes, or null while a query of `more` rows should use the packed ones.
    const PlacedTree* nodes_for(std::int64_t more, bool finite) {
        // Indexed plans omit the default NaN direction. They serve only
        // queries that validate every coordinate before walking the tree.
        if (const PlacedTree* ready = placed.get()) return ready->indexed && !finite ? nullptr : ready;
        const auto seen = rows.fetch_add(more, std::memory_order_relaxed) + more;
        if (2 * seen < std::int64_t(count())) return nullptr;
        const auto& ready = placed.get([&] {
            if (index && finite && count() >= indexed_plan_min_nodes)
                return index_tree(packed(), count(), features);
            return place_tree(packed(), count(), features);
        });
        return ready.indexed && !finite ? nullptr : &ready;
    }
};

bool valid_tree(PyObject* tree, Py_ssize_t features) {
    const Py_ssize_t bytes = PyBytes_GET_SIZE(tree), count = bytes / Py_ssize_t(sizeof(Node));
    if (count > 0 && count <= INT_MAX && bytes % Py_ssize_t(sizeof(Node)) == 0 && features > 0 && features <= INT_MAX)
        return true;
    PyErr_SetString(PyExc_ValueError, "invalid packed tree or feature count");
    return false;
}

void destroy_plan(PyObject* capsule) {
    auto* plan = static_cast<TreePlan*>(PyCapsule_GetPointer(capsule, cpu_query_capsule));
    if (!plan) {
        PyErr_Clear();
        return;
    }
    Py_XDECREF(plan->tree);
    delete plan;
}

PyObject* prepare_query_plan(PyObject* args, bool index) {
    PyObject* tree;
    Py_ssize_t features;
    if (!PyArg_ParseTuple(args, "Sn", &tree, &features) || !valid_tree(tree, features)) return nullptr;
    auto plan = std::make_unique<TreePlan>();
    plan->tree = tree;
    plan->features = std::uint32_t(features);
    plan->index = index;
    PyObject* capsule = PyCapsule_New(plan.get(), cpu_query_capsule, destroy_plan);
    if (!capsule) return nullptr;
    Py_INCREF(tree);
    plan.release();
    return capsule;
}

PyObject* prepare_query(PyObject*, PyObject* args) {
    return prepare_query_plan(args, false);
}

PyObject* prepare_regression_query(PyObject*, PyObject* args) {
    return prepare_query_plan(args, true);
}

// Finds the leaves of a block of rows on the packed nodes. Eight rows go down together, so that their reads overlap.
template <bool finite, class T>
void walk_packed(const char* packed, std::size_t count, const T* x, Py_ssize_t rows, Py_ssize_t features,
                 std::uint32_t* leaves) {
    constexpr int lanes = 8;
    const auto next = [&](std::uint32_t id, const Node& node, const T* row) {
        if (node.left <= Index(id) || node.right <= Index(id) || std::size_t(node.left) >= count ||
            std::size_t(node.right) >= count || node.feature < 0 || node.feature >= features)
            throw InputError("invalid tree node");
        const float value = float(row[node.feature]);
        const bool right = !finite && value != value ? mlx_query::missing_go_right(packed, node)
                                                     : !(value <= node.threshold);
        return std::uint32_t(right ? node.right : node.left);
    };
    for (Py_ssize_t first = 0; first < rows; first += lanes) {
        const int used = int(std::min<Py_ssize_t>(lanes, rows - first));
        std::uint32_t* at = leaves + first;
        std::fill_n(at, used, 0u);
        for (bool all = used == lanes; all;) {
            Node nodes[lanes];
            Index live = 0;
            for (int k = 0; k < lanes; ++k) {
                nodes[k] = load_node(packed, at[k]);
                live |= nodes[k].left;
            }
            all = live >= 0;
            for (int k = 0; all && k < lanes; ++k) at[k] = next(at[k], nodes[k], x + (first + k) * features);
        }
        for (int k = 0; k < used; ++k)
            for (Node node = load_node(packed, at[k]); node.left != -1; node = load_node(packed, at[k]))
                at[k] = next(at[k], node, x + (first + k) * features);
    }
}

// Copies one of `values` per leaf.
void copy_values(const std::uint32_t* leaves, std::size_t rows, const char* values, std::size_t width, char* out) {
    const auto copy = [&](auto size) {
        for (std::size_t i = 0; i < rows; ++i)
            std::memcpy(out + i * size, values + std::size_t(leaves[i]) * size, size);
    };
    // The compiler replaces copies of a known size by a load and a store.
    if (width == 1) copy(std::integral_constant<std::size_t, 1>{});
    else if (width == 4) copy(std::integral_constant<std::size_t, 4>{});
    else if (width == 8) copy(std::integral_constant<std::size_t, 8>{});
    else if (width == 16) copy(std::integral_constant<std::size_t, 16>{});
    else copy(width);
}

// Writes the values of the leaves that the rows reach, or without `values` their numbers. Returns false if `finite`
// holds and a coordinate is not.
template <bool finite, class T>
bool query(TreePlan& plan, const T* data, Py_ssize_t rows, const char* values, std::size_t width, char* out) {
    const auto features = Py_ssize_t(plan.features);
    if constexpr (finite) {
        // Reject common missing-value batches before building a finite-only
        // plan. The block scan below still validates every coordinate.
        if (plan.index && plan.count() >= indexed_plan_min_nodes &&
            !mlx_query::finite_coordinates(data, std::size_t(std::min<Py_ssize_t>(rows * features, 256))))
            return false;
    }
    const double row_bytes = double(features) * sizeof(T);
    const PlacedTree* tree = plan.nodes_for(rows, finite);
    const double tree_bytes = double(plan.count() * sizeof(QueryNode));
    // The indexed layout avoids a separate path-statistics pass. Use the
    // logarithmic size estimate for thread selection in that layout.
    const double walk = tree && tree->indexed ? 1.3 * std::log2(tree_bytes)
        : tree ? mlx_query::walk_ns(tree->shape, tree_bytes, row_bytes) : 5. * std::log2(tree_bytes);
    const auto split = mlx_query::split_rows(rows, double(rows) * (walk + 1. + .013 * row_bytes),
                                             mlx_radius::hardware_threads,
                                             std::ptrdiff_t(mlx_query::cached_rows(row_bytes, 1.)));
    std::atomic<bool> valid{true};
    mlx_radius::run_tasks(split.tasks, split.threads, [&](std::size_t task) {
        const Py_ssize_t first = Py_ssize_t(task) * split.rows, m = std::min(split.rows, rows - first);
        const T* x = data + first * features;
        if constexpr (finite) {
            if (!mlx_query::finite_coordinates(x, std::size_t(m * features))) {
                valid.store(false, std::memory_order_relaxed);
                return;
            }
        }
        std::vector<std::uint32_t> leaves(static_cast<std::size_t>(m));
        if (tree) {
            const std::uint32_t root = 0;
            const QueryNode* nodes = tree->nodes.get();
            std::uint32_t* to = leaves.data();
            if (tree->indexed) {
                mlx_query::walk_trees<finite, true>(nodes, &root, 1, x, m, features, -1,
                    [=](std::ptrdiff_t row, std::uint32_t, std::uint32_t at) { to[row] = at; });
            } else {
                const int steps = mlx_query::fixed_steps(tree->shape.max_depth, tree->shape.depth);
                mlx_query::walk_trees<finite>(nodes, &root, 1, x, m, features, steps,
                    [=](std::ptrdiff_t row, std::uint32_t, std::uint32_t at) { to[row] = nodes[at].leaf; });
            }
        } else {
            walk_packed<finite>(plan.packed(), plan.count(), x, m, features, leaves.data());
        }
        if (values) copy_values(leaves.data(), leaves.size(), values, width, out + std::size_t(first) * width);
        else std::copy(leaves.begin(), leaves.end(), reinterpret_cast<Py_ssize_t*>(out) + first);
    });
    return valid.load(std::memory_order_relaxed);
}

PyObject* tree_query(PyObject* x_obj, PyObject* tree, PyObject* payload, bool check_finite, bool doubles,
                     bool writable_result, PyObject* plan_obj = Py_None) {
    Buffer x;
    if (!get_buffer(x_obj, x, false, "X", doubles ? DType::f64 : DType::f32, 2)) return nullptr;
    const Py_ssize_t rows = x.dim(0), features = x.dim(1);
    if (!valid_tree(tree, features)) return nullptr;
    // Without a plan, or with that of another tree, one for this call.
    TreePlan own;
    own.tree = tree;
    own.features = std::uint32_t(features);
    TreePlan* plan = &own;
    if (plan_obj != Py_None) {
        auto* kept = static_cast<TreePlan*>(PyCapsule_GetPointer(plan_obj, cpu_query_capsule));
        if (!kept) return nullptr;
        if (kept->tree == tree && kept->features == own.features) plan = kept;
    }
    const auto count = Py_ssize_t(own.count());
    const char* values = nullptr;
    Py_ssize_t width = sizeof(Py_ssize_t);
    if (payload != Py_None) {
        if (!PyBytes_Check(payload) || PyBytes_GET_SIZE(payload) == 0 || PyBytes_GET_SIZE(payload) % count != 0) {
            PyErr_SetString(PyExc_ValueError, "expected one fixed-size payload per node");
            return nullptr;
        }
        values = PyBytes_AS_STRING(payload);
        width = PyBytes_GET_SIZE(payload) / count;
    }
    if (rows > PY_SSIZE_T_MAX / width) return PyErr_NoMemory();
    PyObject* result = writable_result ? PyByteArray_FromStringAndSize(nullptr, rows * width)
                                       : PyBytes_FromStringAndSize(nullptr, rows * width);
    if (!result) return nullptr;
    char* out = writable_result ? PyByteArray_AS_STRING(result) : PyBytes_AS_STRING(result);
    const auto run = [&](const auto* data) {
        return check_finite ? query<true>(*plan, data, rows, values, std::size_t(width), out)
                            : query<false>(*plan, data, rows, values, std::size_t(width), out);
    };
    std::exception_ptr error;
    bool valid = true;
    Py_BEGIN_ALLOW_THREADS
    try {
        valid = doubles ? run(x.data<const double>()) : run(x.data<const float>());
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
    {"prepare_query", prepare_query, METH_VARARGS, "Return a plan that keeps the nodes of a packed tree ready for queries."},
    {"prepare_regression_query", prepare_regression_query, METH_VARARGS, "Prepare a packed tree for regression queries."},
    {"fit", fit, METH_VARARGS, "Build a presorted, single-output dense Gini tree."},
    {"predict", predict, METH_VARARGS, "Validate coordinates, traverse and emit per-leaf payloads."},
    {"apply", apply, METH_VARARGS, "Return the terminal node index for each row."},
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_tree_cpu_native", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__tree_cpu_native() {
    PyObject* created = PyModule_Create(&module);
    // The version that the load_extension call in Python expects.
    if (created && PyModule_AddIntConstant(created, "INTERFACE", 2) < 0) Py_CLEAR(created);
    return created;
}
