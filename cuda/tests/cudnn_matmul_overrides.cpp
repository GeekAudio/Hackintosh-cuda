// Raw cuDNN Backend regression for device-resident MATMUL M/N/K overrides.
//
// The fixture intentionally uses padded rank-4 [B, H, M, K] tensors and a
// grouped-query B operand [B, Hkv, K, N].  C's logical M/N tail is padding and
// is expected to receive the MATMUL padding value (zero); row/head/batch pitch
// holes and allocation guards remain untouched.

#include <cudnn.h>
#include <cudnn_backend.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kBatch = 2;
constexpr int64_t kQueryHeads = 4;
constexpr int64_t kKvHeads = 2;
constexpr int64_t kMaxM = 4;
constexpr int64_t kMaxN = 5;
constexpr int64_t kMaxK = 6;
constexpr size_t kGuardElements = 4;
constexpr float kSentinel = 76543.25f;
constexpr int32_t kInt32Sentinel = INT32_C(0x5a5a5a5a);
constexpr int64_t kInt64Sentinel = INT64_C(0x5a5a5a5a5a5a5a5a);

constexpr int64_t kUidA = 4101;
constexpr int64_t kUidB = 4103;
constexpr int64_t kUidC = 4109;
constexpr int64_t kUidM = 4111;
constexpr int64_t kUidN = 4117;
constexpr int64_t kUidK = 4121;

enum LengthMask : unsigned {
    kLengthM = 1u << 0,
    kLengthN = 1u << 1,
    kLengthK = 1u << 2,
    kAllLengths = kLengthM | kLengthN | kLengthK
};

struct Failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check(cudnnStatus_t status, const char *where) {
    if (status != CUDNN_STATUS_SUCCESS) {
        const char *detail = cudnnGetErrorString(status);
        throw Failure(std::string(where) + " returned cuDNN status " +
                      std::to_string(static_cast<int>(status)) + " (" +
                      (detail ? detail : "unknown") + ")");
    }
}

void check(cudaError_t status, const char *where) {
    if (status != cudaSuccess)
        throw Failure(std::string(where) + " returned CUDA status " +
                      std::to_string(static_cast<int>(status)) + " (" +
                      cudaGetErrorString(status) + ")");
}

struct DescriptorArena {
    std::vector<cudnnBackendDescriptor_t> descriptors;

    ~DescriptorArena() {
        for (auto it = descriptors.rbegin(); it != descriptors.rend(); ++it)
            if (*it)
                (void)cudnnBackendDestroyDescriptor(*it);
    }

    DescriptorArena() = default;
    DescriptorArena(const DescriptorArena &) = delete;
    DescriptorArena &operator=(const DescriptorArena &) = delete;

    cudnnBackendDescriptor_t create(cudnnBackendDescriptorType_t type) {
        cudnnBackendDescriptor_t result = nullptr;
        check(cudnnBackendCreateDescriptor(type, &result), "create Backend descriptor");
        descriptors.push_back(result);
        return result;
    }
};

struct DeviceBuffer {
    void *pointer = nullptr;
    size_t size = 0;

    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t bytes) { allocate(bytes); }
    ~DeviceBuffer() { if (pointer) (void)cudaFree(pointer); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer &&other) noexcept
        : pointer(std::exchange(other.pointer, nullptr)),
          size(std::exchange(other.size, 0)) {}
    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
        if (this != &other) {
            if (pointer)
                (void)cudaFree(pointer);
            pointer = std::exchange(other.pointer, nullptr);
            size = std::exchange(other.size, 0);
        }
        return *this;
    }

    void allocate(size_t bytes) {
        if (pointer)
            (void)cudaFree(pointer);
        pointer = nullptr;
        size = bytes;
        if (bytes)
            check(cudaMalloc(&pointer, bytes), "cudaMalloc regression buffer");
    }

    template <typename T>
    T *logical(size_t guard = kGuardElements) const {
        return reinterpret_cast<T *>(pointer) + guard;
    }
};

template <typename T>
struct GuardedArray {
    std::vector<T> values;

    explicit GuardedArray(size_t logical_count, T fill)
        : values(logical_count + 2 * kGuardElements, fill) {}

    T *logical() { return values.data() + kGuardElements; }
    const T *logical() const { return values.data() + kGuardElements; }
    size_t logical_count() const { return values.size() - 2 * kGuardElements; }
    size_t bytes() const { return values.size() * sizeof(T); }
    void fill_logical(T value) {
        std::fill(values.begin() + static_cast<ptrdiff_t>(kGuardElements),
                  values.end() - static_cast<ptrdiff_t>(kGuardElements), value);
    }
    void upload(DeviceBuffer &device, const char *where) const {
        device.allocate(bytes());
        check(cudaMemcpy(device.pointer, values.data(), bytes(), cudaMemcpyHostToDevice), where);
    }
};

constexpr std::array<int64_t, 4> kADims = {kBatch, kQueryHeads, kMaxM, kMaxK};
constexpr std::array<int64_t, 4> kAStrides = {145, 35, 8, 1};
constexpr std::array<int64_t, 4> kBDims = {kBatch, kKvHeads, kMaxK, kMaxN};
constexpr std::array<int64_t, 4> kBStrides = {97, 46, 7, 1};
constexpr std::array<int64_t, 4> kCDims = {kBatch, kQueryHeads, kMaxM, kMaxN};
constexpr std::array<int64_t, 4> kCStrides = {147, 35, 8, 1};
constexpr std::array<int64_t, 4> kLengthDims = {kBatch, kQueryHeads, 1, 1};
constexpr std::array<int64_t, 4> kMStrides = {32, 7, 1, 1};
constexpr std::array<int64_t, 4> kNStrides = {36, 8, 1, 1};
constexpr std::array<int64_t, 4> kKStrides = {40, 9, 1, 1};

size_t storage_span(const int64_t *dimensions, const int64_t *strides, size_t rank) {
    size_t result = 1;
    for (size_t axis = 0; axis < rank; ++axis) {
        if (dimensions[axis] <= 0 || strides[axis] <= 0)
            throw Failure("test geometry has a nonpositive dimension or stride");
        result += static_cast<size_t>(dimensions[axis] - 1) *
                  static_cast<size_t>(strides[axis]);
    }
    return result;
}

const size_t kASpan = storage_span(kADims.data(), kAStrides.data(), 4);
const size_t kBSpan = storage_span(kBDims.data(), kBStrides.data(), 4);
const size_t kCSpan = storage_span(kCDims.data(), kCStrides.data(), 4);
const size_t kLengthSpanM = storage_span(kLengthDims.data(), kMStrides.data(), 4);
const size_t kLengthSpanN = storage_span(kLengthDims.data(), kNStrides.data(), 4);
const size_t kLengthSpanK = storage_span(kLengthDims.data(), kKStrides.data(), 4);

size_t offset4(int64_t b, int64_t h, int64_t row, int64_t column,
               const std::array<int64_t, 4> &strides) {
    return static_cast<size_t>(b * strides[0] + h * strides[1] +
                               row * strides[2] + column * strides[3]);
}

int64_t active_length(unsigned bit, int64_t b, int64_t h, unsigned epoch) {
    if (bit == kLengthM)
        return 1 + ((b * 3 + h * 2 + epoch) % kMaxM);
    if (bit == kLengthN)
        return 1 + ((b * 2 + h * 3 + 2 * epoch) % kMaxN);
    return 1 + ((b + h * 2 + 3 * epoch) % kMaxK);
}

struct HostStorage {
    GuardedArray<float> a{kASpan, kSentinel};
    GuardedArray<float> b{kBSpan, kSentinel};
    GuardedArray<float> c{kCSpan, kSentinel};
    GuardedArray<int32_t> m{kLengthSpanM, kInt32Sentinel};
    GuardedArray<int64_t> n{kLengthSpanN, kInt64Sentinel};
    GuardedArray<int32_t> k{kLengthSpanK, kInt32Sentinel};
    GuardedArray<int32_t> m_broadcast{1, kInt32Sentinel};

    HostStorage() {
        for (int64_t batch = 0; batch < kBatch; ++batch) {
            for (int64_t head = 0; head < kQueryHeads; ++head) {
                for (int64_t row = 0; row < kMaxM; ++row) {
                    for (int64_t inner = 0; inner < kMaxK; ++inner) {
                        const int value = static_cast<int>(
                            (batch * 29 + head * 11 + row * 7 + inner * 3) % 17) - 8;
                        a.logical()[offset4(batch, head, row, inner, kAStrides)] =
                            static_cast<float>(value) * 0.125f;
                    }
                }
            }
            for (int64_t head = 0; head < kKvHeads; ++head) {
                for (int64_t inner = 0; inner < kMaxK; ++inner) {
                    for (int64_t column = 0; column < kMaxN; ++column) {
                        const int value = static_cast<int>(
                            (batch * 13 + head * 19 + inner * 5 + column * 2) % 23) - 11;
                        b.logical()[offset4(batch, head, inner, column, kBStrides)] =
                            static_cast<float>(value) * 0.0625f;
                    }
                }
            }
        }
    }

    void set_epoch(unsigned epoch) {
        m.fill_logical(kInt32Sentinel);
        n.fill_logical(kInt64Sentinel);
        k.fill_logical(kInt32Sentinel);
        for (int64_t batch = 0; batch < kBatch; ++batch) {
            for (int64_t head = 0; head < kQueryHeads; ++head) {
                const size_t m_offset = static_cast<size_t>(batch * kMStrides[0] + head * kMStrides[1]);
                const size_t n_offset = static_cast<size_t>(batch * kNStrides[0] + head * kNStrides[1]);
                const size_t k_offset = static_cast<size_t>(batch * kKStrides[0] + head * kKStrides[1]);
                m.logical()[m_offset] = static_cast<int32_t>(active_length(kLengthM, batch, head, epoch));
                n.logical()[n_offset] = active_length(kLengthN, batch, head, epoch);
                k.logical()[k_offset] = static_cast<int32_t>(active_length(kLengthK, batch, head, epoch));
            }
        }
        m_broadcast.logical()[0] = 2;
    }

    int64_t m_value(int64_t batch, int64_t head, bool dynamic, bool broadcast) const {
        if (!dynamic)
            return kMaxM;
        return broadcast ? m_broadcast.logical()[0] :
            m.logical()[static_cast<size_t>(batch * kMStrides[0] + head * kMStrides[1])];
    }
    int64_t n_value(int64_t batch, int64_t head, bool dynamic) const {
        return dynamic ? n.logical()[static_cast<size_t>(batch * kNStrides[0] + head * kNStrides[1])] : kMaxN;
    }
    int64_t k_value(int64_t batch, int64_t head, bool dynamic) const {
        return dynamic ? k.logical()[static_cast<size_t>(batch * kKStrides[0] + head * kKStrides[1])] : kMaxK;
    }
};

struct DeviceStorage {
    DeviceBuffer a{(kASpan + 2 * kGuardElements) * sizeof(float)};
    DeviceBuffer b{(kBSpan + 2 * kGuardElements) * sizeof(float)};
    DeviceBuffer c{(kCSpan + 2 * kGuardElements) * sizeof(float)};
    DeviceBuffer m{(kLengthSpanM + 2 * kGuardElements) * sizeof(int32_t)};
    DeviceBuffer n{(kLengthSpanN + 2 * kGuardElements) * sizeof(int64_t)};
    DeviceBuffer k{(kLengthSpanK + 2 * kGuardElements) * sizeof(int32_t)};
    DeviceBuffer m_broadcast{(1 + 2 * kGuardElements) * sizeof(int32_t)};

    explicit DeviceStorage(const HostStorage &host) {
        copy_to(a, host.a, "upload A");
        copy_to(b, host.b, "upload B");
        copy_to(c, host.c, "initialize C");
        copy_to(m, host.m, "upload M lengths");
        copy_to(n, host.n, "upload N lengths");
        copy_to(k, host.k, "upload K lengths");
        copy_to(m_broadcast, host.m_broadcast, "upload broadcast M");
    }

    template <typename T>
    static void copy_to(DeviceBuffer &device, const GuardedArray<T> &host, const char *where) {
        check(cudaMemcpy(device.pointer, host.values.data(), host.bytes(), cudaMemcpyHostToDevice), where);
    }

    void upload_lengths(const HostStorage &host) {
        copy_to(m, host.m, "update M lengths");
        copy_to(n, host.n, "update N lengths");
        copy_to(k, host.k, "update K lengths");
        copy_to(m_broadcast, host.m_broadcast, "update broadcast M");
    }

    void reset_c(const HostStorage &host) { copy_to(c, host.c, "reset output sentinel"); }
};

struct GraphSpec {
    unsigned mask = 0;
    bool broadcast_m = false;
    bool malformed_m_rank = false;
    bool malformed_m_type = false;
};

struct MatmulGraph {
    DescriptorArena arena;
    GraphSpec spec;
    cudnnBackendDescriptor_t plan = nullptr;
    size_t workspace_bytes = 0;
    std::unique_ptr<DeviceBuffer> workspace;

    explicit MatmulGraph(GraphSpec graph_spec) : spec(graph_spec) {}
};

void set_attribute(cudnnBackendDescriptor_t descriptor,
                   cudnnBackendAttributeName_t attribute,
                   cudnnBackendAttributeType_t type, int64_t count,
                   const void *values) {
    check(cudnnBackendSetAttribute(descriptor, attribute, type, count,
                                   const_cast<void *>(values)), "set Backend descriptor attribute");
}

cudnnBackendDescriptor_t make_tensor(DescriptorArena &arena, int64_t uid,
                                     cudnnDataType_t data_type,
                                     const int64_t *dimensions,
                                     const int64_t *strides, int64_t rank,
                                     int64_t alignment) {
    auto tensor = arena.create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    bool is_virtual = false;
    set_attribute(tensor, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &data_type);
    set_attribute(tensor, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, rank, dimensions);
    set_attribute(tensor, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, rank, strides);
    set_attribute(tensor, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid);
    set_attribute(tensor, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment);
    set_attribute(tensor, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, 1, &is_virtual);
    check(cudnnBackendFinalize(tensor), "finalize Backend tensor");
    return tensor;
}

void add_length_descriptor(MatmulGraph &graph, cudnnBackendDescriptor_t operation,
                           unsigned bit, bool malformed_rank, bool malformed_type) {
    std::array<int64_t, 4> dimensions = {kBatch, kQueryHeads, 1, 1};
    std::array<int64_t, 4> strides = kMStrides;
    cudnnDataType_t data_type = CUDNN_DATA_INT32;
    int64_t uid = kUidM;
    cudnnBackendAttributeName_t attribute = CUDNN_ATTR_OPERATION_MATMUL_GEMM_M_OVERRIDE_DESC;
    const int64_t *dims = dimensions.data();
    const int64_t *tensor_strides = strides.data();
    int64_t rank = 4;
    int64_t alignment = 4;

    if (bit == kLengthN) {
        strides = kNStrides;
        data_type = CUDNN_DATA_INT64;
        uid = kUidN;
        attribute = CUDNN_ATTR_OPERATION_MATMUL_GEMM_N_OVERRIDE_DESC;
        alignment = 8;
    } else if (bit == kLengthK) {
        strides = kKStrides;
        uid = kUidK;
        attribute = CUDNN_ATTR_OPERATION_MATMUL_GEMM_K_OVERRIDE_DESC;
    }
    if (bit == kLengthM && graph.spec.broadcast_m) {
        dimensions = {1, 1, 1, 1};
        strides = {1, 1, 1, 1};
        dims = dimensions.data();
        tensor_strides = strides.data();
        rank = 1;
    }
    if (bit == kLengthM && malformed_rank) {
        rank = 2;
        dims = dimensions.data();
        tensor_strides = strides.data();
    }
    if (bit == kLengthM && malformed_type)
        data_type = CUDNN_DATA_INT8;

    auto tensor = make_tensor(graph.arena, uid, data_type, dims,
                              tensor_strides, rank, alignment);
    set_attribute(operation, attribute, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensor);
}

std::unique_ptr<MatmulGraph> build_graph(cudnnHandle_t handle, GraphSpec spec) {
    auto graph = std::make_unique<MatmulGraph>(spec);
    auto &arena = graph->arena;
    auto a = make_tensor(arena, kUidA, CUDNN_DATA_FLOAT,
                         kADims.data(), kAStrides.data(), 4, 16);
    auto b = make_tensor(arena, kUidB, CUDNN_DATA_FLOAT,
                         kBDims.data(), kBStrides.data(), 4, 16);
    auto c = make_tensor(arena, kUidC, CUDNN_DATA_FLOAT,
                         kCDims.data(), kCStrides.data(), 4, 16);

    auto matmul_descriptor = arena.create(CUDNN_BACKEND_MATMUL_DESCRIPTOR);
    cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
    double padding_value = 0.0;
    set_attribute(matmul_descriptor, CUDNN_ATTR_MATMUL_COMP_TYPE,
                  CUDNN_TYPE_DATA_TYPE, 1, &compute_type);
    set_attribute(matmul_descriptor, CUDNN_ATTR_MATMUL_PADDING_VALUE,
                  CUDNN_TYPE_DOUBLE, 1, &padding_value);
    check(cudnnBackendFinalize(matmul_descriptor), "finalize MATMUL descriptor");

    auto operation = arena.create(CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR);
    set_attribute(operation, CUDNN_ATTR_OPERATION_MATMUL_ADESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &a);
    set_attribute(operation, CUDNN_ATTR_OPERATION_MATMUL_BDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &b);
    set_attribute(operation, CUDNN_ATTR_OPERATION_MATMUL_CDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &c);
    set_attribute(operation, CUDNN_ATTR_OPERATION_MATMUL_DESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &matmul_descriptor);
    if (spec.mask & kLengthM)
        add_length_descriptor(*graph, operation, kLengthM,
                              spec.malformed_m_rank, spec.malformed_m_type);
    if (spec.mask & kLengthN)
        add_length_descriptor(*graph, operation, kLengthN, false, false);
    if (spec.mask & kLengthK)
        add_length_descriptor(*graph, operation, kLengthK, false, false);
    check(cudnnBackendFinalize(operation), "finalize MATMUL operation");

    auto operation_graph = arena.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    set_attribute(operation_graph, CUDNN_ATTR_OPERATIONGRAPH_OPS,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &operation);
    set_attribute(operation_graph, CUDNN_ATTR_OPERATIONGRAPH_HANDLE,
                  CUDNN_TYPE_HANDLE, 1, &handle);
    auto status = cudnnBackendFinalize(operation_graph);
    if (!spec.mask) {
        if (status != CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH)
            throw Failure("standalone 4:2 MATMUL must reject non-broadcast batch dimensions");
        return nullptr;
    }
    check(status, "finalize operation graph");

    auto engine = arena.create(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    int64_t global_index = 0;
    set_attribute(engine, CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &operation_graph);
    set_attribute(engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64,
                  1, &global_index);
    check(cudnnBackendFinalize(engine), "finalize engine");

    auto config = arena.create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    set_attribute(config, CUDNN_ATTR_ENGINECFG_ENGINE,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine);
    check(cudnnBackendFinalize(config), "finalize engine config");

    graph->plan = arena.create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    set_attribute(graph->plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE,
                  CUDNN_TYPE_HANDLE, 1, &handle);
    set_attribute(graph->plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &config);
    check(cudnnBackendFinalize(graph->plan), "finalize execution plan");
    int64_t workspace_size = 0;
    int64_t returned_count = 1;
    check(cudnnBackendGetAttribute(graph->plan,
                                   CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                   CUDNN_TYPE_INT64, 1, &returned_count,
                                   &workspace_size), "query execution workspace");
    if (returned_count != 1 || workspace_size < 0)
        throw Failure("execution plan returned an invalid workspace size");
    graph->workspace_bytes = static_cast<size_t>(workspace_size);
    if (graph->workspace_bytes)
        graph->workspace = std::make_unique<DeviceBuffer>(graph->workspace_bytes);
    return graph;
}

struct Bindings {
    void *a = nullptr;
    void *b = nullptr;
    void *c = nullptr;
    void *m = nullptr;
    void *n = nullptr;
    void *k = nullptr;
};

Bindings bindings_for(const GraphSpec &spec, DeviceStorage &device) {
    Bindings result;
    result.a = device.a.logical<float>();
    result.b = device.b.logical<float>();
    result.c = device.c.logical<float>();
    result.m = spec.broadcast_m ? static_cast<void *>(device.m_broadcast.logical<int32_t>()) :
                                  static_cast<void *>(device.m.logical<int32_t>());
    result.n = device.n.logical<int64_t>();
    result.k = device.k.logical<int32_t>();
    return result;
}

std::vector<void *> ordered_pointers(const GraphSpec &spec, const Bindings &bindings) {
    std::vector<void *> result{bindings.a, bindings.b, bindings.c};
    if (spec.mask & kLengthM) result.push_back(bindings.m);
    if (spec.mask & kLengthN) result.push_back(bindings.n);
    if (spec.mask & kLengthK) result.push_back(bindings.k);
    return result;
}

std::vector<int64_t> ordered_uids(const GraphSpec &spec) {
    std::vector<int64_t> result{kUidA, kUidB, kUidC};
    if (spec.mask & kLengthM) result.push_back(kUidM);
    if (spec.mask & kLengthN) result.push_back(kUidN);
    if (spec.mask & kLengthK) result.push_back(kUidK);
    return result;
}

cudnnBackendDescriptor_t make_variant_pack(MatmulGraph &graph,
                                           const std::vector<void *> &pointers) {
    const auto uids = ordered_uids(graph.spec);
    if (uids.size() != pointers.size())
        throw Failure("variant pack UID and pointer counts differ");
    auto pack = graph.arena.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    void *workspace = graph.workspace ? graph.workspace->pointer : nullptr;
    set_attribute(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
                  static_cast<int64_t>(uids.size()), uids.data());
    set_attribute(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR,
                  static_cast<int64_t>(pointers.size()), pointers.data());
    set_attribute(pack, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR,
                  1, &workspace);
    check(cudnnBackendFinalize(pack), "finalize variant pack");
    return pack;
}

void execute(cudnnHandle_t handle, MatmulGraph &graph,
             cudnnBackendDescriptor_t pack, const char *where) {
    check(cudnnBackendExecute(handle, graph.plan, pack), where);
}

void download(const DeviceBuffer &device, std::vector<float> &values,
              size_t bytes, const char *where) {
    check(cudaMemcpy(values.data(), device.pointer, bytes, cudaMemcpyDeviceToHost), where);
}

void verify_full_output(const HostStorage &host, const DeviceStorage &device,
                        const GraphSpec &spec, bool expected_current_lengths,
                        const char *label) {
    std::vector<float> expected = host.c.values;
    for (int64_t batch = 0; batch < kBatch; ++batch) {
        for (int64_t head = 0; head < kQueryHeads; ++head) {
            const int64_t m_limit = host.m_value(batch, head,
                expected_current_lengths && (spec.mask & kLengthM), spec.broadcast_m);
            const int64_t n_limit = host.n_value(batch, head,
                expected_current_lengths && (spec.mask & kLengthN));
            const int64_t k_limit = host.k_value(batch, head,
                expected_current_lengths && (spec.mask & kLengthK));
            const int64_t kv_head = head / (kQueryHeads / kKvHeads);
            for (int64_t row = 0; row < kMaxM; ++row) {
                for (int64_t column = 0; column < kMaxN; ++column) {
                    const size_t out = offset4(batch, head, row, column, kCStrides) + kGuardElements;
                    if (row >= m_limit || column >= n_limit) {
                        expected[out] = 0.0f;
                        continue;
                    }
                    float sum = 0.0f;
                    for (int64_t inner = 0; inner < k_limit; ++inner) {
                        const float a = host.a.logical()[offset4(batch, head, row, inner, kAStrides)];
                        const float b = host.b.logical()[offset4(batch, kv_head, inner, column, kBStrides)];
                        sum += a * b;
                    }
                    expected[out] = sum;
                }
            }
        }
    }

    std::vector<float> actual(host.c.values.size());
    download(device.c, actual, host.c.bytes(), "read MATMUL output");
    for (size_t index = 0; index < actual.size(); ++index) {
        const bool is_logical = index >= kGuardElements &&
                                index < kGuardElements + kCSpan;
        bool is_matrix_element = false;
        if (is_logical) {
            const size_t offset = index - kGuardElements;
            for (int64_t batch = 0; batch < kBatch && !is_matrix_element; ++batch)
                for (int64_t head = 0; head < kQueryHeads && !is_matrix_element; ++head)
                    for (int64_t row = 0; row < kMaxM && !is_matrix_element; ++row)
                        for (int64_t column = 0; column < kMaxN; ++column)
                            if (offset == offset4(batch, head, row, column, kCStrides)) {
                                is_matrix_element = true;
                                break;
                            }
        }
        if (!is_matrix_element) {
            if (actual[index] != kSentinel)
                throw Failure(std::string(label) +
                              ": output pitch hole or guard was modified at element " +
                              std::to_string(index));
            continue;
        }
        const float want = expected[index];
        const float got = actual[index];
        const float tolerance = 2.0e-4f + 2.0e-5f * std::fabs(want);
        if (!std::isfinite(got) || std::fabs(got - want) > tolerance)
            throw Failure(std::string(label) +
                          ": output value mismatch at element " +
                          std::to_string(index) + ", got=" + std::to_string(got) +
                          ", want=" + std::to_string(want));
    }
}

void verify_unchanged_c(const HostStorage &host, const DeviceBuffer &device,
                        const char *label) {
    std::vector<float> actual(host.c.values.size());
    download(device, actual, host.c.bytes(), label);
    if (actual != host.c.values)
        throw Failure(std::string(label) + ": C was modified before rejection");
}

void upload_epoch(HostStorage &host, DeviceStorage &device, unsigned epoch) {
    host.set_epoch(epoch);
    device.upload_lengths(host);
}

void run_independent_override(cudnnHandle_t handle, HostStorage &host,
                               DeviceStorage &device, unsigned bit,
                               const char *label) {
    GraphSpec spec;
    spec.mask = bit;
    auto graph = build_graph(handle, spec);
    upload_epoch(host, device, 2);
    device.reset_c(host);
    const Bindings bindings = bindings_for(spec, device);
    const auto pointers = ordered_pointers(spec, bindings);
    auto pack = make_variant_pack(*graph, pointers);
    execute(handle, *graph, pack, label);
    cudaStream_t stream = nullptr;
    check(cudnnGetStream(handle, &stream), "get cuDNN stream after MATMUL");
    check(cudaStreamSynchronize(stream), "synchronize MATMUL override");
    verify_full_output(host, device, spec, true, label);
    std::printf("PASS cuDNN Backend MATMUL %s override: rank-4 B/H, padded GQA, mixed integer length ABI\n",
                label);
}

void run_broadcast_m_override(cudnnHandle_t handle, HostStorage &host,
                              DeviceStorage &device) {
    GraphSpec spec;
    spec.mask = kLengthM;
    spec.broadcast_m = true;
    auto graph = build_graph(handle, spec);
    upload_epoch(host, device, 1);
    device.reset_c(host);
    auto pack = make_variant_pack(*graph, ordered_pointers(spec, bindings_for(spec, device)));
    execute(handle, *graph, pack, "execute rank-1 broadcast M override");
    cudaStream_t stream = nullptr;
    check(cudnnGetStream(handle, &stream), "get stream after broadcast M");
    check(cudaStreamSynchronize(stream), "synchronize broadcast M override");
    verify_full_output(host, device, spec, true, "rank-1 broadcast M override");
    std::puts("PASS cuDNN Backend MATMUL rank-1 [1] INT32 broadcast override");
}

void run_graph_replay(cudnnHandle_t handle, cudaStream_t stream,
                      HostStorage &host, DeviceStorage &device) {
    GraphSpec spec;
    spec.mask = kAllLengths;
    auto graph = build_graph(handle, spec);
    upload_epoch(host, device, 1);
    device.reset_c(host);
    const Bindings bindings = bindings_for(spec, device);
    auto pack = make_variant_pack(*graph, ordered_pointers(spec, bindings));

    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          "begin MATMUL override graph capture");
    cudnnStatus_t execute_status = cudnnBackendExecute(handle, graph->plan, pack);
    cudaGraph_t captured_graph = nullptr;
    cudaError_t end_status = cudaStreamEndCapture(stream, &captured_graph);
    check(execute_status, "capture MATMUL override execute");
    check(end_status, "end MATMUL override graph capture");
    if (!captured_graph)
        throw Failure("MATMUL override capture returned a null CUDA graph");
    cudaGraphExec_t executable = nullptr;
    check(cudaGraphInstantiate(&executable, captured_graph), "instantiate MATMUL override graph");
    size_t node_count = 0;
    check(cudaGraphGetNodes(captured_graph, nullptr, &node_count), "query captured graph nodes");
    if (node_count == 0)
        throw Failure("MATMUL override capture produced an empty CUDA graph");

    for (unsigned epoch : {2u, 3u}) {
        upload_epoch(host, device, epoch);
        device.reset_c(host);
        check(cudaGraphLaunch(executable, stream), "replay MATMUL override graph");
        check(cudaStreamSynchronize(stream), "synchronize MATMUL override graph replay");
        verify_full_output(host, device, spec, true, "replayed changed M/N/K device lengths");
    }
    (void)cudaGraphExecDestroy(executable);
    (void)cudaGraphDestroy(captured_graph);
    std::printf("PASS cuDNN Backend MATMUL CUDA Graph replays changed M/N/K device lengths (%zu nodes)\n",
                node_count);
}

void run_bad_descriptor(cudnnHandle_t handle, HostStorage &host,
                        DeviceStorage &device, bool wrong_type,
                        const char *label) {
    GraphSpec spec;
    spec.mask = kLengthM;
    spec.malformed_m_rank = !wrong_type;
    spec.malformed_m_type = wrong_type;
    device.reset_c(host);
    bool rejected = false;
    try {
        auto graph = build_graph(handle, spec);
        upload_epoch(host, device, 1);
        auto pointers = ordered_pointers(spec, bindings_for(spec, device));
        auto pack = make_variant_pack(*graph, pointers);
        const cudnnStatus_t status = cudnnBackendExecute(handle, graph->plan, pack);
        if (status != CUDNN_STATUS_SUCCESS)
            rejected = true;
    } catch (const Failure &) {
        rejected = true;
    }
    cudaStream_t stream = nullptr;
    check(cudnnGetStream(handle, &stream), "get stream after invalid descriptor");
    check(cudaStreamSynchronize(stream), "synchronize invalid descriptor rejection");
    verify_unchanged_c(host, device.c, label);
    if (!rejected)
        throw Failure(std::string(label) + ": malformed M descriptor was accepted");
    std::printf("PASS cuDNN Backend MATMUL rejects %s before any C write\n", label);
}

void run_short_binding(cudnnHandle_t handle, cudaStream_t stream,
                       HostStorage &host, DeviceStorage &device,
                       unsigned binding_index, const char *label) {
    GraphSpec spec;
    spec.mask = kAllLengths;
    auto graph = build_graph(handle, spec);
    upload_epoch(host, device, 1);
    device.reset_c(host);
    const auto full_bindings = bindings_for(spec, device);
    auto pointers = ordered_pointers(spec, full_bindings);
    if (binding_index >= pointers.size())
        throw Failure("short-binding index is outside the variant pack");

    const size_t spans[] = {kASpan, kBSpan, kCSpan,
                            kLengthSpanM, kLengthSpanN, kLengthSpanK};
    const size_t element_sizes[] = {sizeof(float), sizeof(float), sizeof(float),
                                    sizeof(int32_t), sizeof(int64_t), sizeof(int32_t)};
    const size_t short_bytes = (kGuardElements + spans[binding_index] - 1) *
                               element_sizes[binding_index];
    DeviceBuffer short_buffer(short_bytes);
    check(cudaMemset(short_buffer.pointer, 0xA5, short_bytes), "initialize short binding");
    pointers[binding_index] = reinterpret_cast<unsigned char *>(short_buffer.pointer) +
                              kGuardElements * element_sizes[binding_index];
    auto pack = make_variant_pack(*graph, pointers);
    const cudnnStatus_t status = cudnnBackendExecute(handle, graph->plan, pack);
    if (status == CUDNN_STATUS_SUCCESS)
        throw Failure(std::string(label) + ": undersized binding was accepted");
    check(cudaStreamSynchronize(stream), "synchronize rejected short binding");
    if (binding_index == 2) {
        std::vector<unsigned char> actual(short_bytes);
        std::vector<unsigned char> sentinel(short_bytes, 0xA5);
        check(cudaMemcpy(actual.data(), short_buffer.pointer, short_bytes,
                         cudaMemcpyDeviceToHost), "read rejected short C binding");
        if (actual != sentinel)
            throw Failure("short C binding was partially written before rejection");
    } else {
        verify_unchanged_c(host, device.c, label);
    }
    std::printf("PASS cuDNN Backend MATMUL rejects undersized %s binding before C writes\n", label);
}

int run() {
    check(cudaSetDevice(0), "select CUDA device 0");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create CUDA stream");
    cudnnHandle_t handle = nullptr;
    check(cudnnCreate(&handle), "create cuDNN handle");
    try {
        check(cudnnSetStream(handle, stream), "set cuDNN stream");
        HostStorage host;
        host.set_epoch(0);
        DeviceStorage device(host);

        build_graph(handle, GraphSpec{});
        std::puts("PASS standalone MATMUL rejects grouped heads outside attention without overrides");
        run_independent_override(handle, host, device, kLengthM, "M");
        run_independent_override(handle, host, device, kLengthN, "N");
        run_independent_override(handle, host, device, kLengthK, "K");
        run_broadcast_m_override(handle, host, device);
        run_graph_replay(handle, stream, host, device);
        run_bad_descriptor(handle, host, device, false, "wrong-rank M override");
        run_bad_descriptor(handle, host, device, true, "unsupported-type M override");
        run_short_binding(handle, stream, host, device, 0, "A");
        run_short_binding(handle, stream, host, device, 1, "B");
        run_short_binding(handle, stream, host, device, 2, "C");
        run_short_binding(handle, stream, host, device, 3, "M");
        run_short_binding(handle, stream, host, device, 4, "N");
        run_short_binding(handle, stream, host, device, 5, "K");
        check(cudnnDestroy(handle), "destroy cuDNN handle");
        handle = nullptr;
        check(cudaStreamDestroy(stream), "destroy CUDA stream");
        stream = nullptr;
    } catch (...) {
        if (handle)
            (void)cudnnDestroy(handle);
        if (stream)
            (void)cudaStreamDestroy(stream);
        throw;
    }
    std::puts("PASS cuDNN Backend MATMUL device override suite");
    return 0;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL cuDNN Backend MATMUL override regression: %s\n",
                     error.what());
        return 1;
    }
}
