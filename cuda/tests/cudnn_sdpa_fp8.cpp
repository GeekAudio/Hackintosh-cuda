#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Shape = std::array<int64_t, 4>;
constexpr size_t guard = 32;
constexpr uint8_t canary = 0xA5;

struct Geometry {
    int batches;
    int query_heads;
    int key_heads;
    int value_heads;
    int query_tokens;
    int max_kv_tokens;
    int depth;
    int key_page_size;
    int value_page_size;
    int physical_blocks;
    bool paged;
    bool causal;
    bool bottom_right;
};

constexpr Geometry small_dense{2, 2, 1, 1, 2, 5, 16, 2, 3, 8, false, true, true};
constexpr Geometry small_paged{2, 2, 1, 1, 2, 5, 16, 2, 3, 8, true, false, false};
constexpr Geometry qwen3_decode{1, 32, 8, 8, 1, 1024, 128, 64, 64, 24, true, false, false};

int page_count(int length, int page_size) {
    return (length + page_size - 1) / page_size;
}
int key_page_count(const Geometry &geometry) {
    return page_count(geometry.max_kv_tokens, geometry.key_page_size);
}
int value_page_count(const Geometry &geometry) {
    return page_count(geometry.max_kv_tokens, geometry.value_page_size);
}

void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
void check(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}
void check(cudnnStatus_t status) {
    require(status == CUDNN_STATUS_SUCCESS, cudnnGetErrorString(status));
}

size_t width(cudnnDataType_t type) {
    if (type == CUDNN_DATA_FLOAT || type == CUDNN_DATA_INT32) return 4;
    if (type == CUDNN_DATA_INT64) return 8;
    return 1;
}

float decode_fp8(uint8_t bits, cudnnDataType_t type) {
    const bool negative = (bits & 0x80u) != 0;
    float value;
    if (type == CUDNN_DATA_FP8_E4M3) {
        const unsigned exponent = (bits >> 3) & 0x0fu;
        const unsigned mantissa = bits & 0x07u;
        if (exponent == 0x0f && mantissa == 0x07)
            return std::numeric_limits<float>::quiet_NaN();
        value = exponent == 0
            ? std::ldexp(static_cast<float>(mantissa), -9)
            : std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f,
                         static_cast<int>(exponent) - 7);
    } else {
        const unsigned exponent = (bits >> 2) & 0x1fu;
        const unsigned mantissa = bits & 0x03u;
        if (exponent == 0x1f)
            return mantissa == 0
                ? (negative ? -INFINITY : INFINITY)
                : std::numeric_limits<float>::quiet_NaN();
        value = exponent == 0
            ? std::ldexp(static_cast<float>(mantissa), -16)
            : std::ldexp(1.0f + static_cast<float>(mantissa) / 4.0f,
                         static_cast<int>(exponent) - 15);
    }
    return negative ? -value : value;
}

uint8_t encode_fp8_rne_satfinite(float value, cudnnDataType_t type) {
    if (std::isnan(value)) return 0x7f;
    const uint8_t sign = std::signbit(value) ? 0x80 : 0;
    const float magnitude = std::abs(value);
    const float maximum = type == CUDNN_DATA_FP8_E4M3 ? 448.0f : 57344.0f;
    float best_distance = std::numeric_limits<float>::infinity();
    uint8_t best = 0;
    for (unsigned candidate = 0; candidate < 128; ++candidate) {
        const uint8_t code = static_cast<uint8_t>(candidate);
        const unsigned exponent = type == CUDNN_DATA_FP8_E4M3
            ? (code >> 3) & 0x0f : (code >> 2) & 0x1f;
        const unsigned mantissa = type == CUDNN_DATA_FP8_E4M3
            ? code & 0x07 : code & 0x03;
        if ((type == CUDNN_DATA_FP8_E4M3 && exponent == 0x0f && mantissa == 0x07) ||
            (type == CUDNN_DATA_FP8_E5M2 && exponent == 0x1f))
            continue;
        const float decoded = decode_fp8(code, type);
        const float distance = std::abs(decoded - std::min(magnitude, maximum));
        if (distance < best_distance ||
            (distance == best_distance && (code & 1u) == 0 && (best & 1u) != 0)) {
            best_distance = distance;
            best = code;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

struct Buffer {
    void *pointer{};
    Buffer() = default;
    explicit Buffer(size_t bytes) { check(cudaMalloc(&pointer, bytes)); }
    ~Buffer() { if (pointer) cudaFree(pointer); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    Buffer(Buffer &&other) noexcept : pointer(other.pointer) { other.pointer = nullptr; }
    Buffer &operator=(Buffer &&other) noexcept {
        if (this != &other) {
            if (pointer) cudaFree(pointer);
            pointer = other.pointer;
            other.pointer = nullptr;
        }
        return *this;
    }
};

struct Tensor {
    Shape dim{};
    Shape stride{};
    cudnnDataType_t type{};
    size_t element_width{};
    std::vector<uint8_t> host;
    Buffer device;

    static Shape contiguous(Shape shape) {
        Shape result{};
        result[3] = 1;
        result[2] = shape[3];
        result[1] = shape[2] * result[2];
        result[0] = shape[1] * result[1];
        return result;
    }
    Tensor(Shape shape, cudnnDataType_t data_type, Shape strides = {})
        : dim(shape), stride(strides == Shape{} ? contiguous(shape) : strides),
          type(data_type), element_width(width(data_type)),
          host(guard + storage_size() + guard, canary), device(host.size()) {}

    size_t storage_size() const {
        const int64_t last = (dim[0] - 1) * stride[0] +
                             (dim[1] - 1) * stride[1] +
                             (dim[2] - 1) * stride[2] +
                             (dim[3] - 1) * stride[3];
        return static_cast<size_t>(last + 1) * element_width;
    }
    size_t offset(int b, int h = 0, int s = 0, int d = 0) const {
        return guard + static_cast<size_t>(b * stride[0] + h * stride[1] +
                                           s * stride[2] + d * stride[3]) * element_width;
    }
    void *data() const { return static_cast<uint8_t *>(device.pointer) + guard; }
    void put_byte(size_t at, uint8_t value) { host[at] = value; }
    void put_int32(size_t at, int32_t value) { std::memcpy(host.data() + at, &value, 4); }
    void put_int64(size_t at, int64_t value) { std::memcpy(host.data() + at, &value, 8); }
    void put_float(size_t at, float value) { std::memcpy(host.data() + at, &value, 4); }
    void upload() { check(cudaMemcpy(device.pointer, host.data(), host.size(), cudaMemcpyHostToDevice)); }
    void upload_async(cudaStream_t stream) {
        check(cudaMemcpyAsync(device.pointer, host.data(), host.size(), cudaMemcpyHostToDevice, stream));
    }
    std::vector<uint8_t> download() const {
        std::vector<uint8_t> actual(host.size());
        check(cudaMemcpy(actual.data(), device.pointer, actual.size(), cudaMemcpyDeviceToHost));
        return actual;
    }
    void assert_unchanged(const char *label) const {
        require(download() == host, label);
    }
};

struct Descriptor {
    cudnnBackendDescriptor_t value{};
    ~Descriptor() { if (value) cudnnBackendDestroyDescriptor(value); }
    Descriptor() = default;
    Descriptor(const Descriptor &) = delete;
    Descriptor &operator=(const Descriptor &) = delete;
    void create(cudnnBackendDescriptorType_t type) {
        check(cudnnBackendCreateDescriptor(type, &value));
    }
    void set(cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
             const void *data, int64_t count = 1) {
        check(cudnnBackendSetAttribute(value, name, type, count, data));
    }
    void finalize() { check(cudnnBackendFinalize(value)); }
};

struct Session {
    cudaStream_t stream{};
    cudnnHandle_t handle{};
    Session() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudnnCreate(&handle));
        check(cudnnSetStream(handle, stream));
    }
    ~Session() { cudnnDestroy(handle); cudaStreamDestroy(stream); }
};

void describe(Descriptor &descriptor, const Tensor &tensor, int64_t uid) {
    const int64_t alignment = 16;
    descriptor.create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    descriptor.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &tensor.type);
    descriptor.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, tensor.dim.data(), 4);
    descriptor.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, tensor.stride.data(), 4);
    descriptor.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &uid);
    descriptor.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, &alignment);
    descriptor.finalize();
}

void describe_graph_tensor(Descriptor &descriptor, const Shape &dim,
                           const Shape &stride, cudnnDataType_t type,
                           int64_t uid, bool is_virtual, bool by_value,
                           cudnnBackendDescriptor_t ragged_offsets = nullptr) {
    const int64_t alignment = 16;
    descriptor.create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    descriptor.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &type);
    descriptor.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, dim.data(), 4);
    descriptor.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, stride.data(), 4);
    descriptor.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &uid);
    descriptor.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, &alignment);
    if (is_virtual)
        descriptor.set(CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, &is_virtual);
    if (by_value)
        descriptor.set(CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, &by_value);
    if (ragged_offsets)
        descriptor.set(CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC,
                       CUDNN_TYPE_BACKEND_DESCRIPTOR, &ragged_offsets);
    descriptor.finalize();
}

struct CausalBand {
    Descriptor fill, left, right;
    std::array<Descriptor, 3> scores;
    Descriptor right_op, left_op, graph;
    alignas(16) float fill_value = -std::numeric_limits<float>::infinity();
    alignas(16) float left_value{};
    alignas(16) int32_t right_value = 0;
    std::array<int64_t, 3> uids{200, 201, 202};
    std::vector<int64_t> input_uids;
    std::vector<void *> input_pointers;

    void build(const Geometry &geometry, const Descriptor &qlen,
               const Descriptor &kvlen) {
        const Shape shape{geometry.batches, geometry.query_heads,
                          geometry.query_tokens, geometry.max_kv_tokens};
        const Shape stride = Tensor::contiguous(shape);
        for (size_t i = 0; i < scores.size(); ++i)
            describe_graph_tensor(scores[i], shape, stride, CUDNN_DATA_FLOAT,
                                  uids[i], true, false);
        const Shape scalar{1, 1, 1, 1};
        left_value = static_cast<float>(geometry.max_kv_tokens + 1);
        describe_graph_tensor(fill, scalar, scalar, CUDNN_DATA_FLOAT, 210, false, true);
        describe_graph_tensor(left, scalar, scalar, CUDNN_DATA_FLOAT, 211, false, true);
        describe_graph_tensor(right, scalar, scalar, CUDNN_DATA_INT32, 212, false, true);
        input_uids = {210, 211, 212};
        input_pointers = {&fill_value, &left_value, &right_value};

        const auto make_band = [&](Descriptor &op, cudnnPointwiseMode_t mode,
                                   size_t from, const Descriptor &bound,
                                   cudnnBackendAttributeName_t bound_attr) {
            op.create(CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR);
            op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_XDESC,
                   CUDNN_TYPE_BACKEND_DESCRIPTOR, &scores[from].value);
            op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_YDESC,
                   CUDNN_TYPE_BACKEND_DESCRIPTOR, &scores[from + 1].value);
            op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_BDESC,
                   CUDNN_TYPE_BACKEND_DESCRIPTOR, &fill.value);
            op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE,
                   CUDNN_TYPE_POINTWISE_MODE, &mode);
            op.set(bound_attr, CUDNN_TYPE_BACKEND_DESCRIPTOR, &bound.value);
            if (geometry.bottom_right) {
                op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_QDESC,
                       CUDNN_TYPE_BACKEND_DESCRIPTOR, &qlen.value);
                op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_KVDESC,
                       CUDNN_TYPE_BACKEND_DESCRIPTOR, &kvlen.value);
            }
            op.finalize();
        };
        make_band(right_op, CUDNN_POINTWISE_CMP_GE, 0, right,
                  CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SHIFT_RIGHT_BOUND_DESC);
        make_band(left_op, CUDNN_POINTWISE_CMP_GT, 1, left,
                  CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_LEFT_BOUND_DESC);
        const cudnnBackendDescriptor_t ops[] = {left_op.value, right_op.value};
        graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, ops, 2);
        graph.finalize();
    }

    void attach(Descriptor &operation) const {
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH,
                      CUDNN_TYPE_BACKEND_DESCRIPTOR, &graph.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_INPUT_UID,
                      CUDNN_TYPE_INT64, &uids.front());
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_OUTPUT_UID,
                      CUDNN_TYPE_INT64, &uids.back());
    }
};

struct ScaleSet {
    float dq, dk, dv, ds, scale_s, scale_o, attention;
};
struct PageState {
    std::vector<int32_t> key_pages;
    std::vector<int32_t> value_pages;
    std::vector<int32_t> qlen;
    std::vector<int64_t> kvlen;
    ScaleSet scales{};
};

PageState make_state(const Geometry &geometry, unsigned phase) {
    PageState state{};
    const int kp = key_page_count(geometry);
    const int vp = value_page_count(geometry);
    state.key_pages.resize(static_cast<size_t>(geometry.batches * kp));
    state.value_pages.resize(static_cast<size_t>(geometry.batches * vp));
    state.qlen.resize(static_cast<size_t>(geometry.batches));
    state.kvlen.resize(static_cast<size_t>(geometry.batches));
    if (geometry.max_kv_tokens == 1024) {
        static const ScaleSet scales[] = {
            {0.625f, 0.75f, 1.25f, 0.375f, 7.25f, 1.75f, 0.0883883476f},
            {1.25f, 0.5f, 0.625f, 0.25f, 11.5f, 2.5f, 0.0883883476f},
            {0.75f, 1.5f, 0.5f, 0.5f, 5.75f, 1.25f, 0.0883883476f},
        };
        state.scales = scales[phase];
        state.qlen[0] = 1;
        state.kvlen[0] = phase == 1 ? geometry.max_kv_tokens : 63;
        for (int page = 0; page < kp; ++page) {
            state.key_pages[page] = (static_cast<int>(phase) * 3 + 2 + page * 5) % geometry.physical_blocks;
            state.value_pages[page] = (static_cast<int>(phase) * 7 + 1 + page * 7) % geometry.physical_blocks;
        }
    } else {
        static const ScaleSet scales[] = {
            {0.5f, 0.75f, 1.25f, 0.375f, 5.5f, 1.75f, 0.625f},
            {1.25f, 0.5f, 0.625f, 0.25f, 7.25f, 2.5f, 0.5f},
            {0.75f, 1.5f, 0.5f, 0.5f, 3.75f, 1.25f, 0.875f},
        };
        state.scales = scales[phase];
        if (phase == 0) {
            state.qlen = {2, 1}; state.kvlen = {5, 4};
            state.key_pages = {0, 1, 2, 0, 3, 4};
            state.value_pages = {0, 1, 0, 2};
        } else if (phase == 1) {
            state.qlen = {1, 2}; state.kvlen = {3, 2};
            state.key_pages = {1, 2, 3, 1, 4, 5};
            state.value_pages = {1, 2, 1, 3};
        } else {
            state.qlen = {2, 2}; state.kvlen = {4, 3};
            state.key_pages = {4, 1, 6, 4, 7, 2};
            state.value_pages = {4, 0, 4, 5};
        }
    }
    return state;
}

constexpr std::array<uint8_t, 16> finite_codes{
    0x18, 0x20, 0x28, 0x30, 0x38, 0x3c, 0x40, 0x44,
    0x98, 0xa0, 0xa8, 0xb0, 0xb8, 0xbc, 0xc0, 0xc4};

uint8_t input_code(int a, int b, int c, int d, int bias) {
    const unsigned index = static_cast<unsigned>(a * 7 + b * 11 + c * 5 + d * 3 + bias);
    return finite_codes[index % finite_codes.size()];
}

struct Reference {
    std::vector<uint8_t> output;
    float amax_s{};
    float amax_o{};
};

struct Case {
    const Geometry geometry;
    const cudnnDataType_t fp8_type;
    Session session;
    Tensor q, k, v, o, qlen, kvlen, table_k, table_v;
    Tensor attention_scale, descale_q, descale_k, descale_v, descale_s;
    Tensor scale_s, scale_o, amax_s, amax_o;
    Descriptor qd, kd, vd, od, qlend, kvlend, table_kd, table_vd;
    Descriptor attention_scaled, descale_qd, descale_kd, descale_vd, descale_sd;
    Descriptor scale_sd, scale_od, amax_sd, amax_od;
    CausalBand band;
    Descriptor operation, graph, engine, config, plan, pack;
    Buffer workspace;
    std::vector<int64_t> uids;
    std::vector<void *> pointers;
    int64_t workspace_bytes{};

    Case(Geometry shape, cudnnDataType_t format)
        : geometry(shape), fp8_type(format),
          q({shape.batches, shape.query_heads, shape.query_tokens, shape.depth}, format),
          k(shape.paged ? Shape{shape.physical_blocks, shape.key_heads, shape.key_page_size, shape.depth}
                        : Shape{shape.batches, shape.key_heads, shape.max_kv_tokens, shape.depth}, format),
          v(shape.paged ? Shape{shape.physical_blocks, shape.value_heads, shape.value_page_size, shape.depth}
                        : Shape{shape.batches, shape.value_heads, shape.max_kv_tokens, shape.depth}, format),
          o({shape.batches, shape.query_heads, shape.query_tokens, shape.depth}, format),
          qlen({shape.batches, 1, 1, 1}, CUDNN_DATA_INT32),
          kvlen({shape.batches, 1, 1, 1}, CUDNN_DATA_INT64),
          table_k({shape.batches, 1, key_page_count(shape), 1}, CUDNN_DATA_INT32),
          table_v({shape.batches, 1, value_page_count(shape), 1}, CUDNN_DATA_INT32),
          attention_scale({1, 1, 1, 1}, CUDNN_DATA_FLOAT),
          descale_q({1, 1, 1, 1}, CUDNN_DATA_FLOAT),
          descale_k({1, 1, 1, 1}, CUDNN_DATA_FLOAT),
          descale_v({1, 1, 1, 1}, CUDNN_DATA_FLOAT),
          descale_s({1, 1, 1, 1}, CUDNN_DATA_FLOAT),
          scale_s({1, 1, 1, 1}, CUDNN_DATA_FLOAT),
          scale_o({1, 1, 1, 1}, CUDNN_DATA_FLOAT),
          amax_s({1, 1, 1, 1}, CUDNN_DATA_FLOAT),
          amax_o({1, 1, 1, 1}, CUDNN_DATA_FLOAT) {
        require(shape.query_heads % shape.key_heads == 0 &&
                shape.query_heads % shape.value_heads == 0,
                "GQA head counts must divide evenly");
        initialize_inputs();
        make_descriptors();
        build_plan();
    }

    void initialize_inputs() {
        for (int b = 0; b < geometry.batches; ++b)
            for (int h = 0; h < geometry.query_heads; ++h)
                for (int s = 0; s < geometry.query_tokens; ++s)
                    for (int d = 0; d < geometry.depth; ++d)
                        q.put_byte(q.offset(b, h, s, d), input_code(b, h, s, d, 1));
        const int blocks = geometry.paged ? geometry.physical_blocks : geometry.batches;
        for (int block = 0; block < blocks; ++block)
            for (int h = 0; h < geometry.key_heads; ++h)
                for (int token = 0; token < (geometry.paged ? geometry.key_page_size : geometry.max_kv_tokens); ++token)
                    for (int d = 0; d < geometry.depth; ++d)
                        k.put_byte(k.offset(block, h, token, d), input_code(block, h, token, d, 2));
        for (int block = 0; block < blocks; ++block)
            for (int h = 0; h < geometry.value_heads; ++h)
                for (int token = 0; token < (geometry.paged ? geometry.value_page_size : geometry.max_kv_tokens); ++token)
                    for (int d = 0; d < geometry.depth; ++d)
                        v.put_byte(v.offset(block, h, token, d), input_code(block, h, token, d, 6));
        q.upload(); k.upload(); v.upload();
    }

    void make_descriptors() {
        describe(qd, q, 100); describe(kd, k, 101);
        describe(vd, v, 102); describe(od, o, 103);
        describe(qlend, qlen, 104); describe(kvlend, kvlen, 105);
        describe(table_kd, table_k, 106); describe(table_vd, table_v, 107);
        describe(attention_scaled, attention_scale, 108);
        describe(descale_qd, descale_q, 109); describe(descale_kd, descale_k, 110);
        describe(descale_vd, descale_v, 111); describe(descale_sd, descale_s, 112);
        describe(scale_sd, scale_s, 113); describe(scale_od, scale_o, 114);
        describe(amax_sd, amax_s, 115); describe(amax_od, amax_o, 116);
    }

    void build_plan() {
        operation.create(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &qd.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &kd.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &vd.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &od.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &attention_scaled.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_QDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &qlend.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_KVDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &kvlend.value);
        if (geometry.paged) {
            operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_KDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &table_kd.value);
            operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_VDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &table_vd.value);
        }
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_QDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_qd.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_KDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_kd.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_VDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_vd.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_SDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_sd.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_SDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &scale_sd.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_ODESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &scale_od.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_SDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &amax_sd.value);
        operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_ODESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &amax_od.value);
        if (geometry.causal) {
            band.build(geometry, qlend, kvlend);
            band.attach(operation);
        }
        operation.finalize();

        graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, &operation.value);
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, &session.handle);
        graph.finalize();
        engine.create(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
        const int64_t index = 0;
        engine.set(CUDNN_ATTR_ENGINE_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, &graph.value);
        engine.set(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, &index);
        engine.finalize();
        config.create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
        config.set(CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, &engine.value);
        config.finalize();
        plan.create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
        plan.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, &config.value);
        plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, &session.handle);
        plan.finalize();
        int64_t returned = 0;
        check(cudnnBackendGetAttribute(plan.value, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                       CUDNN_TYPE_INT64, 1, &returned, &workspace_bytes));
        require(returned == 1 && workspace_bytes >= 0, "unexpected FP8 SDPA workspace size");
        workspace = Buffer(static_cast<size_t>(workspace_bytes ? workspace_bytes : 1));
        append(100, q); append(101, k); append(102, v); append(103, o);
        append(104, qlen); append(105, kvlen);
        if (geometry.paged) { append(106, table_k); append(107, table_v); }
        append(108, attention_scale); append(109, descale_q); append(110, descale_k);
        append(111, descale_v); append(112, descale_s); append(113, scale_s);
        append(114, scale_o); append(115, amax_s); append(116, amax_o);
        if (geometry.causal) {
            uids.insert(uids.end(), band.input_uids.begin(), band.input_uids.end());
            pointers.insert(pointers.end(), band.input_pointers.begin(), band.input_pointers.end());
        }
        pack.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, pointers.data(), pointers.size());
        pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, uids.data(), uids.size());
        pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, &workspace.pointer);
        pack.finalize();
    }

    void append(int64_t uid, Tensor &tensor) {
        uids.push_back(uid);
        pointers.push_back(tensor.data());
    }

    void reject_missing_descale_s() {
        Descriptor incomplete;
        incomplete.create(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &qd.value);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &kd.value);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &vd.value);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &od.value);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &attention_scaled.value);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_QDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_qd.value);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_KDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_kd.value);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_VDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_vd.value);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_SDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &scale_sd.value);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_ODESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &scale_od.value);
        incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_ODESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &amax_od.value);
        if (geometry.paged) {
            incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_KDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &table_kd.value);
            incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_VDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &table_vd.value);
            incomplete.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_KVDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &kvlend.value);
        }
        const cudnnStatus_t result = cudnnBackendFinalize(incomplete.value);
        require(result == CUDNN_STATUS_BAD_PARAM,
                "FP8 SDPA accepted a missing descale_s descriptor");
    }

    void reject_dense_ragged_query_offsets() {
        if (geometry.paged)
            return;

        Descriptor ragged_offsets, ragged_qd, invalid_operation, invalid_graph;
        const Shape offset_shape{geometry.batches + 1, 1, 1, 1};
        const Shape offset_stride = Tensor::contiguous(offset_shape);
        describe_graph_tensor(ragged_offsets, offset_shape, offset_stride,
                              CUDNN_DATA_INT32, 117, false, false);
        describe_graph_tensor(ragged_qd, q.dim, q.stride, fp8_type, 118,
                              false, false, ragged_offsets.value);

        invalid_operation.create(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &ragged_qd.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &kd.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &vd.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &od.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR,
                              &attention_scaled.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_QDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &qlend.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_KVDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &kvlend.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_QDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_qd.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_KDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_kd.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_VDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_vd.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_SDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &descale_sd.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_SDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &scale_sd.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_ODESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &scale_od.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_SDESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &amax_sd.value);
        invalid_operation.set(CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_ODESC,
                              CUDNN_TYPE_BACKEND_DESCRIPTOR, &amax_od.value);
        invalid_operation.finalize();

        const cudnnBackendDescriptor_t operations[] = {invalid_operation.value};
        invalid_graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        invalid_graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS,
                          CUDNN_TYPE_BACKEND_DESCRIPTOR, operations, 1);
        invalid_graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE,
                          &session.handle);
        const cudnnStatus_t result = cudnnBackendFinalize(invalid_graph.value);
        require(result == CUDNN_STATUS_NOT_SUPPORTED_GRAPH_PATTERN,
                "dense FP8 SDPA accepted a ragged Q tensor descriptor");
    }

    void reject_short_amax_binding() {
        Buffer short_amax(65);
        std::vector<void *> invalid_pointers = pointers;
        const auto amax = std::find(uids.begin(), uids.end(), 116);
        require(amax != uids.end(), "amax_o uid was not present in variant pack");
        const size_t index = static_cast<size_t>(amax - uids.begin());
        invalid_pointers[index] = static_cast<uint8_t *>(short_amax.pointer) + 64;
        Descriptor invalid_pack;
        invalid_pack.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        invalid_pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR,
                         invalid_pointers.data(), invalid_pointers.size());
        invalid_pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
                         uids.data(), uids.size());
        invalid_pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, &workspace.pointer);
        invalid_pack.finalize();
        const cudnnStatus_t result =
            cudnnBackendExecute(session.handle, plan.value, invalid_pack.value);
        if (result != CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND)
            std::fprintf(stderr, "short amax_o binding returned cuDNN status %d\n", static_cast<int>(result));
        require(result == CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND,
                "one-byte FP32 amax_o binding was not rejected before execution");
        o.assert_unchanged("short amax_o binding modified SDPA output");
        amax_s.assert_unchanged("short amax_o binding modified amax_s");
        amax_o.assert_unchanged("short amax_o binding modified its allocation");
    }

    void set_state(const PageState &state) {
        const int kp = key_page_count(geometry);
        const int vp = value_page_count(geometry);
        for (int b = 0; b < geometry.batches; ++b) {
            qlen.put_int32(qlen.offset(b), state.qlen[b]);
            kvlen.put_int64(kvlen.offset(b), state.kvlen[b]);
        }
        if (geometry.paged) {
            for (int b = 0; b < geometry.batches; ++b) {
                for (int page = 0; page < kp; ++page)
                    table_k.put_int32(table_k.offset(b, 0, page), state.key_pages[b * kp + page]);
                for (int page = 0; page < vp; ++page)
                    table_v.put_int32(table_v.offset(b, 0, page), state.value_pages[b * vp + page]);
            }
        }
        attention_scale.put_float(guard, state.scales.attention);
        descale_q.put_float(guard, state.scales.dq); descale_k.put_float(guard, state.scales.dk);
        descale_v.put_float(guard, state.scales.dv); descale_s.put_float(guard, state.scales.ds);
        scale_s.put_float(guard, state.scales.scale_s); scale_o.put_float(guard, state.scales.scale_o);
    }

    void upload_state(const PageState &state, cudaStream_t stream) {
        set_state(state);
        qlen.upload_async(stream); kvlen.upload_async(stream);
        if (geometry.paged) { table_k.upload_async(stream); table_v.upload_async(stream); }
        attention_scale.upload_async(stream); descale_q.upload_async(stream);
        descale_k.upload_async(stream); descale_v.upload_async(stream);
        descale_s.upload_async(stream); scale_s.upload_async(stream); scale_o.upload_async(stream);
    }

    void initialize_output() {
        std::fill(o.host.begin(), o.host.end(), canary);
        std::fill(amax_s.host.begin(), amax_s.host.end(), canary);
        std::fill(amax_o.host.begin(), amax_o.host.end(), canary);
        o.upload(); amax_s.upload(); amax_o.upload();
    }

    uint8_t read_q(int b, int h, int s, int d) const {
        return q.host[q.offset(b, h, s, d)];
    }
    uint8_t read_k(const PageState &state, int b, int query_head, int token, int d) const {
        const int head = query_head / (geometry.query_heads / geometry.key_heads);
        if (!geometry.paged) return k.host[k.offset(b, head, token, d)];
        const int page = state.key_pages[b * key_page_count(geometry) + token / geometry.key_page_size];
        return k.host[k.offset(page, head, token % geometry.key_page_size, d)];
    }
    uint8_t read_v(const PageState &state, int b, int query_head, int token, int d) const {
        const int head = query_head / (geometry.query_heads / geometry.value_heads);
        if (!geometry.paged) return v.host[v.offset(b, head, token, d)];
        const int page = state.value_pages[b * value_page_count(geometry) + token / geometry.value_page_size];
        return v.host[v.offset(page, head, token % geometry.value_page_size, d)];
    }

    Reference reference(const PageState &state, bool quantize_s = true) const {
        Reference result{o.host, 0.0f, 0.0f};
        std::vector<float> scores(static_cast<size_t>(geometry.max_kv_tokens));
        std::vector<float> probabilities(static_cast<size_t>(geometry.max_kv_tokens));
        std::vector<float> stored_probabilities(static_cast<size_t>(geometry.max_kv_tokens));
        for (int b = 0; b < geometry.batches; ++b) {
            const int valid_q = std::clamp(state.qlen[b], 0, geometry.query_tokens);
            const int valid_kv = static_cast<int>(std::clamp<int64_t>(
                state.kvlen[b], 0, geometry.max_kv_tokens));
            for (int h = 0; h < geometry.query_heads; ++h) {
                for (int qi = 0; qi < geometry.query_tokens; ++qi) {
                    if (qi >= valid_q) {
                        for (int d = 0; d < geometry.depth; ++d)
                            result.output[o.offset(b, h, qi, d)] = 0;
                        continue;
                    }
                    const int diagonal = qi + (geometry.bottom_right ? valid_kv - valid_q : 0);
                    const int first = geometry.causal
                        ? std::max(0, diagonal - geometry.max_kv_tokens) : 0;
                    const int last = geometry.causal
                        ? std::min(valid_kv, diagonal + 1) : valid_kv;
                    float maximum = -std::numeric_limits<float>::infinity();
                    for (int token = first; token < last; ++token) {
                        float dot = 0.0f;
                        for (int d = 0; d < geometry.depth; ++d) {
                            const float qvalue = decode_fp8(read_q(b, h, qi, d), fp8_type);
                            const float kvalue = decode_fp8(read_k(state, b, h, token, d), fp8_type);
                            dot = std::fma(qvalue, kvalue, dot);
                        }
                        scores[token] = dot * state.scales.attention;
                        scores[token] *= state.scales.dq;
                        scores[token] *= state.scales.dk;
                        maximum = std::max(maximum, scores[token]);
                    }
                    float denominator = 0.0f;
                    for (int token = first; token < last; ++token) {
                        scores[token] = std::exp(scores[token] - maximum);
                        denominator += scores[token];
                    }
                    for (int token = first; token < last; ++token) {
                        probabilities[token] = scores[token] / denominator;
                        result.amax_s = std::max(result.amax_s, std::abs(probabilities[token]));
                        float scaled = probabilities[token] * state.scales.scale_s;
                        if (quantize_s)
                            scaled = decode_fp8(encode_fp8_rne_satfinite(scaled, fp8_type), fp8_type);
                        stored_probabilities[token] = scaled;
                    }
                    for (int d = 0; d < geometry.depth; ++d) {
                        float output = 0.0f;
                        for (int token = first; token < last; ++token) {
                            const float value = decode_fp8(read_v(state, b, h, token, d), fp8_type);
                            output = std::fma(stored_probabilities[token], value, output);
                        }
                        output *= state.scales.ds;
                        output *= state.scales.dv;
                        result.amax_o = std::max(result.amax_o, std::abs(output));
                        result.output[o.offset(b, h, qi, d)] =
                            encode_fp8_rne_satfinite(output * state.scales.scale_o, fp8_type);
                    }
                }
            }
        }
        return result;
    }

    void require_scale_s_rounding_effect(const PageState &state) const {
        const Reference quantized = reference(state, true);
        const Reference unquantized = reference(state, false);
        bool differs = false;
        for (int b = 0; b < geometry.batches; ++b)
            for (int h = 0; h < geometry.query_heads; ++h)
                for (int s = 0; s < geometry.query_tokens; ++s)
                    for (int d = 0; d < geometry.depth; ++d) {
                        const size_t at = o.offset(b, h, s, d);
                        differs |= quantized.output[at] != unquantized.output[at];
                    }
        require(differs, "FP8 scale_s quantization did not distinguish the rounded S path");
    }

    void verify(const PageState &state, const char *label) const {
        const Reference expected = reference(state);
        const std::vector<uint8_t> actual = o.download();
        for (int b = 0; b < geometry.batches; ++b)
            for (int h = 0; h < geometry.query_heads; ++h)
                for (int s = 0; s < geometry.query_tokens; ++s)
                    for (int d = 0; d < geometry.depth; ++d) {
                        const size_t at = o.offset(b, h, s, d);
                        if (actual[at] != expected.output[at]) {
                            std::fprintf(stderr, "%s O(%d,%d,%d,%d) got 0x%02x expected 0x%02x\n",
                                         label, b, h, s, d, actual[at], expected.output[at]);
                            throw std::runtime_error("FP8 SDPA output disagreed with the independent CPU reference");
                        }
                    }
        const auto verify_scalar = [](const Tensor &tensor, float expected_value, const char *name) {
            const auto bytes = tensor.download();
            float actual_value = 0.0f;
            std::memcpy(&actual_value, bytes.data() + guard, sizeof(actual_value));
            const float tolerance = 3.0e-5f + std::abs(expected_value) * 3.0e-5f;
            if (!std::isfinite(actual_value) || std::abs(actual_value - expected_value) > tolerance) {
                std::fprintf(stderr, "%s got %.9g expected %.9g\n", name, actual_value, expected_value);
                throw std::runtime_error(name);
            }
            require(std::all_of(bytes.begin(), bytes.begin() + guard,
                                [](uint8_t byte) { return byte == canary; }), "amax output overwrote its prefix guard");
            require(std::all_of(bytes.end() - guard, bytes.end(),
                                [](uint8_t byte) { return byte == canary; }), "amax output overwrote its suffix guard");
        };
        verify_scalar(amax_s, expected.amax_s, "amax_s mismatch");
        verify_scalar(amax_o, expected.amax_o, "amax_o mismatch");
        require(std::all_of(actual.begin(), actual.begin() + guard,
                            [](uint8_t byte) { return byte == canary; }), "FP8 SDPA output overwrote its prefix guard");
        require(std::all_of(actual.end() - guard, actual.end(),
                            [](uint8_t byte) { return byte == canary; }), "FP8 SDPA output overwrote its suffix guard");
    }
};

void run_case(const Geometry &geometry, cudnnDataType_t type) {
    Case test(geometry, type);
    const PageState initial = make_state(geometry, 0);
    test.upload_state(initial, test.session.stream);
    check(cudaStreamSynchronize(test.session.stream));
    test.initialize_output();
    test.reject_missing_descale_s();
    test.reject_dense_ragged_query_offsets();
    test.reject_short_amax_binding();
    test.require_scale_s_rounding_effect(initial);
    check(cudnnBackendExecute(test.session.handle, test.plan.value, test.pack.value));
    check(cudaStreamSynchronize(test.session.stream));
    test.verify(initial, "FP8 SDPA direct");

    cudaStream_t producer{};
    cudaEvent_t ready{};
    cudaGraph_t captured{};
    cudaGraphExec_t executable{};
    check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    check(cudaStreamBeginCapture(test.session.stream, cudaStreamCaptureModeGlobal));
    const cudnnStatus_t capture_status =
        cudnnBackendExecute(test.session.handle, test.plan.value, test.pack.value);
    const cudaError_t end_status = cudaStreamEndCapture(test.session.stream, &captured);
    check(end_status); check(capture_status);
    require(captured != nullptr, "FP8 SDPA CUDA Graph capture returned a null graph");
    check(cudaGraphInstantiate(&executable, captured, 0));
    for (unsigned phase : {1u, 2u}) {
        const PageState replay = make_state(geometry, phase);
        test.initialize_output();
        test.upload_state(replay, producer);
        check(cudaEventRecord(ready, producer));
        check(cudaStreamWaitEvent(test.session.stream, ready, 0));
        check(cudaGraphLaunch(executable, test.session.stream));
        check(cudaStreamSynchronize(test.session.stream));
        check(cudaStreamSynchronize(producer));
        test.verify(replay, "FP8 SDPA graph replay");
    }
    check(cudaGraphExecDestroy(executable)); check(cudaGraphDestroy(captured));
    check(cudaEventDestroy(ready)); check(cudaStreamDestroy(producer));

    if (geometry.query_heads == 32) {
        std::printf("PASS cuDNN Backend Qwen3-8B FP8 decode GQA Hq=32 Hkv=8 D=128 Sq=1 maxKV=1024, independently paged K/V, scale_s FP8 rounding, CPU oracle, amax S/O and event-ordered graph replay 63->1024->63 with changed page maps\n");
    } else {
        const char *layout = geometry.paged ? "independent paged K/V" : "dense K/V";
        const char *mask = geometry.causal ? "bottom-right causal" : "length/padding";
        std::printf("PASS cuDNN Backend FP8 SDPA %s %s GQA, independent quantized CPU oracle, non-unit scale/descale, scale_s rounding, amax S/O, %s and two event-ordered graph replays%s\n",
                    layout, type == CUDNN_DATA_FP8_E4M3 ? "E4M3" : "E5M2", mask,
                    geometry.paged ? " including shortened KV lengths and remapped K/V pages" : "");
    }
}

void run_all() {
    for (cudnnDataType_t type : {CUDNN_DATA_FP8_E4M3, CUDNN_DATA_FP8_E5M2}) {
        run_case(small_dense, type);
        run_case(small_paged, type);
    }
    run_case(qwen3_decode, CUDNN_DATA_FP8_E4M3);
}

} // namespace

int main() {
    try {
        run_all();
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "cuDNN scaled FP8 SDPA regression failed: %s\n", error.what());
        return 1;
    }
}
