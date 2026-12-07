// Exact dense CART for Apple Silicon. The native buffer, GCD worker and
// exception primitives are shared with the native radius engine.
#include "_tree_builder.h"

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace {
using namespace mlx_tree;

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

inline Node load_node(const char* bytes, Index id) {
    Node node;
    std::memcpy(&node, bytes + std::size_t(id) * sizeof(Node), sizeof(Node));
    return node;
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
            else std::memcpy(dst, src, width);
        }
    }
};

template <class T, bool check_tree, bool check_finite>
bool traverse(const T* data, Py_ssize_t rows, Py_ssize_t features,
              const char* bytes, Py_ssize_t nodes, const QueryOutput& output) {
    constexpr int block = 256;
    // A few thousand rows per worker amortizes GCD scheduling on small batches.
    const int workers = int(std::min<Py_ssize_t>(std::thread::hardware_concurrency(),
                                                 (rows + 2047) / 2048));
    std::atomic<bool> valid{true};
    parallel_for((rows + block - 1) / block, workers,
                 double(rows) * (32. + (check_finite ? .15 * features : 0.)),
                 [&](std::size_t chunk) {
        const Py_ssize_t begin = Py_ssize_t(chunk) * block;
        const Py_ssize_t end = std::min<Py_ssize_t>(begin + block, rows);
        if constexpr (check_finite) {
            if (!finite_coordinates(data + begin * features, (end - begin) * features)) {
                valid.store(false, std::memory_order_relaxed);
                return;
            }
        }
        auto next_finite = [&](Index id, const Node& node, Py_ssize_t row) {
            if constexpr (check_tree) check_links(node, id, nodes, features);
            return static_cast<float>(data[row * features + node.feature]) <= node.threshold
                ? node.left : node.right;
        };
        Py_ssize_t start_row = begin;
        if constexpr (check_finite) {
            // Load independent paths together to overlap dependent feature and
            // node reads. Once the first lane reaches a leaf, finish the others.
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
                        ids[k] = next_finite(ids[k], batch[k], start_row + k);
                }
                for (int k = 0; k < lanes; ++k) {
                    Index id = ids[k];
                    Node node = load_node(bytes, id);
                    while (node.left != -1) {
                        id = next_finite(id, node, start_row + k);
                        node = load_node(bytes, id);
                    }
                    output.write(start_row + k, id);
                }
            }
        }
        for (Py_ssize_t i = start_row; i < end; ++i) {
            const T* row = data + i * features;
            Index id = 0;
            while (true) {
                const Node node = load_node(bytes, id);
                if (node.left == -1) break;
                if constexpr (check_tree) check_links(node, id, nodes, features);
                const float v = static_cast<float>(row[node.feature]);
                if constexpr (!check_finite) {
                    if (std::isnan(v)) {
                        id = load_node(bytes, node.left).samples > load_node(bytes, node.right).samples
                            ? node.left : node.right;
                        continue;
                    }
                }
                id = v <= node.threshold ? node.left : node.right;
            }
            output.write(i, id);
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
                     bool check_finite, bool doubles, bool writable_result) {
    Buffer x;
    if (!get_buffer(x_obj, x, false, "X", doubles ? DType::f64 : DType::f32, 2)) return nullptr;
    const Py_ssize_t rows = x.dim(0), features = x.dim(1);
    const Py_ssize_t length = PyBytes_GET_SIZE(tree);
    const char* bytes = PyBytes_AS_STRING(tree);
    const Py_ssize_t nodes = length / sizeof(Node);
    if (nodes == 0 || nodes > INT_MAX || length % sizeof(Node) || features <= 0) {
        PyErr_SetString(PyExc_ValueError, "invalid tree or feature count");
        return nullptr;
    }
    const char* values = nullptr;
    Py_ssize_t width = sizeof(Py_ssize_t);
    if (payload != Py_None) {
        if (!PyBytes_Check(payload) || PyBytes_GET_SIZE(payload) == 0 ||
            PyBytes_GET_SIZE(payload) % nodes) {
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
    std::exception_ptr error;
    bool valid = true;
    Py_BEGIN_ALLOW_THREADS
    try {
        if (doubles) {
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
    PyObject *x_obj, *tree, *payload;
    int check_finite = 1, doubles = 0;
    if (!PyArg_ParseTuple(args, "OSO|pp", &x_obj, &tree, &payload, &check_finite, &doubles))
        return nullptr;
    return tree_query(x_obj, tree, payload, check_finite, doubles, true);
}

PyMethodDef methods[] = {
    {"host_cpu_ticks", host_cpu_ticks, METH_NOARGS, "Return host (busy, idle) ticks modulo 2**32, or None."},
    {"fit", fit, METH_VARARGS, "Build a presorted, single-output dense Gini tree."},
    {"predict", predict, METH_VARARGS, "Validate coordinates, traverse and emit per-leaf payloads."},
    {"apply", apply, METH_VARARGS, "Return the terminal node index for each row."},
    {nullptr, nullptr, 0, nullptr},
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_tree_cpu_native", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__tree_cpu_native() { return PyModule_Create(&module); }
