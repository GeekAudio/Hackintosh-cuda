#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int m = 16;
constexpr int n = 16;
constexpr int k = 16;
constexpr int batches = 2;
constexpr int guard_bytes = 128;
constexpr uint8_t input_guard = 0xa5;
constexpr uint8_t output_guard = 0xcd;

enum class Fp8Format { e4m3, e5m2 };
enum class OutputType { f32, f16, bf16 };

float load_output(const uint8_t *source, OutputType type);

const char *format_name(Fp8Format format) {
    return format == Fp8Format::e4m3 ? "E4M3" : "E5M2";
}

const char *output_name(OutputType type) {
    switch (type) {
    case OutputType::f32: return "FP32";
    case OutputType::f16: return "FP16";
    case OutputType::bf16: return "BF16";
    }
    return "unknown";
}

const char *data_type_name(cudaDataType_t type) {
    switch (type) {
    case CUDA_R_32F: return "FP32";
    case CUDA_R_16F: return "FP16";
    case CUDA_R_16BF: return "BF16";
    default: return "unsupported";
    }
}

void check_cuda(cudaError_t status, const char *where) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}

void check_blas(cublasStatus_t status, const char *where) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(where) + ": cuBLASLt status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes) {
        check_cuda(cudaMalloc(&pointer_, bytes), "cudaMalloc");
    }

    ~DeviceBuffer() {
        if (pointer_)
            (void)cudaFree(pointer_);
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    void *data() const { return pointer_; }
    size_t size() const { return bytes_; }

    void upload(const void *source) const {
        check_cuda(cudaMemcpy(pointer_, source, bytes_, cudaMemcpyHostToDevice),
                   "upload device buffer");
    }

    void download(void *destination) const {
        check_cuda(cudaMemcpy(destination, pointer_, bytes_, cudaMemcpyDeviceToHost),
                   "download device buffer");
    }

private:
    void *pointer_{};
    size_t bytes_{};
};

class LtDescriptors {
public:
    ~LtDescriptors() {
        if (preference) (void)cublasLtMatmulPreferenceDestroy(preference);
        if (operation) (void)cublasLtMatmulDescDestroy(operation);
        if (a_layout) (void)cublasLtMatrixLayoutDestroy(a_layout);
        if (b_layout) (void)cublasLtMatrixLayoutDestroy(b_layout);
        if (c_layout) (void)cublasLtMatrixLayoutDestroy(c_layout);
        if (d_layout) (void)cublasLtMatrixLayoutDestroy(d_layout);
        if (classic_handle)
            (void)cublasDestroy_v2(classic_handle);
        else if (handle)
            (void)cublasLtDestroy(handle);
    }

    cublasLtHandle_t handle{};
    cublasHandle_t classic_handle{};
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t a_layout{}, b_layout{}, c_layout{}, d_layout{};
    cublasLtMatmulPreference_t preference{};
};

struct BiasOptions {
    bool enabled{};
    bool explicit_type{};
    cudaDataType_t type{CUDA_R_32F};
    int64_t batch_stride{};
    cublasLtOrder_t order_a{CUBLASLT_ORDER_COL};
    cublasLtOrder_t order_b{CUBLASLT_ORDER_COL};
    cublasLtOrder_t order_cd{CUBLASLT_ORDER_COL};
};

size_t output_width(OutputType type) {
    return type == OutputType::f32 ? sizeof(float) : sizeof(uint16_t);
}

size_t data_type_width(cudaDataType_t type) {
    switch (type) {
    case CUDA_R_32F: return sizeof(float);
    case CUDA_R_16F:
    case CUDA_R_16BF: return sizeof(uint16_t);
    default: throw std::runtime_error("unsupported test bias data type");
    }
}

float decode_bias_value(const uint8_t *source, cudaDataType_t type) {
    switch (type) {
    case CUDA_R_32F: return load_output(source, OutputType::f32);
    case CUDA_R_16F: return load_output(source, OutputType::f16);
    case CUDA_R_16BF: return load_output(source, OutputType::bf16);
    default: throw std::runtime_error("unsupported test bias data type");
    }
}

cudaDataType_t default_bias_type(OutputType output_type) {
    switch (output_type) {
    case OutputType::f32: return CUDA_R_16BF;
    case OutputType::f16: return CUDA_R_16F;
    case OutputType::bf16: return CUDA_R_16BF;
    }
    return CUDA_R_16BF;
}

cudaDataType_t output_cuda_type(OutputType type) {
    switch (type) {
    case OutputType::f32: return CUDA_R_32F;
    case OutputType::f16: return CUDA_R_16F;
    case OutputType::bf16: return CUDA_R_16BF;
    }
    return CUDA_R_32F;
}

float decode_fp8(uint8_t encoded, Fp8Format format) {
    const bool negative = (encoded & 0x80u) != 0;
    const uint32_t exponent = format == Fp8Format::e4m3
        ? ((encoded >> 3) & 0x0fu) : ((encoded >> 2) & 0x1fu);
    const uint32_t mantissa = format == Fp8Format::e4m3
        ? (encoded & 0x07u) : (encoded & 0x03u);
    float value;
    if (format == Fp8Format::e4m3) {
        if (exponent == 0x0fu && mantissa == 7u)
            return NAN;
        value = exponent == 0
            ? std::ldexp(static_cast<float>(mantissa), -9)
            : std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f,
                         static_cast<int>(exponent) - 7);
    } else {
        if (exponent == 0x1fu)
            return mantissa == 0
                ? (negative ? -INFINITY : INFINITY) : NAN;
        value = exponent == 0
            ? std::ldexp(static_cast<float>(mantissa), -16)
            : std::ldexp(1.0f + static_cast<float>(mantissa) / 4.0f,
                         static_cast<int>(exponent) - 15);
    }
    return negative ? -value : value;
}

uint8_t fp8_code(size_t index, Fp8Format format) {
    static constexpr std::array<uint8_t, 14> e4m3_codes{
        0x18, 0x20, 0x28, 0x30, 0x38, 0x40, 0x44,
        0x98, 0xa0, 0xa8, 0xb0, 0xb8, 0xc0, 0xc4};
    static constexpr std::array<uint8_t, 14> e5m2_codes{
        0x28, 0x30, 0x34, 0x38, 0x3a, 0x3c, 0x40,
        0xa8, 0xb0, 0xb4, 0xb8, 0xba, 0xbc, 0xc0};
    return format == Fp8Format::e4m3
        ? e4m3_codes[index % e4m3_codes.size()]
        : e5m2_codes[index % e5m2_codes.size()];
}

cudaDataType_t fp8_cuda_type(Fp8Format format) {
    return format == Fp8Format::e4m3 ? CUDA_R_8F_E4M3 : CUDA_R_8F_E5M2;
}

void store_output(uint8_t *destination, float value, OutputType type) {
    if (type == OutputType::f32) {
        std::memcpy(destination, &value, sizeof(value));
        return;
    }

    if (type == OutputType::f16) {
        const _Float16 converted = static_cast<_Float16>(value);
        uint16_t bits{};
        std::memcpy(&bits, &converted, sizeof(bits));
        std::memcpy(destination, &bits, sizeof(bits));
        return;
    }

    uint32_t bits{};
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    const uint16_t bf16 = static_cast<uint16_t>(rounded >> 16);
    std::memcpy(destination, &bf16, sizeof(bf16));
}

float load_output(const uint8_t *source, OutputType type) {
    if (type == OutputType::f32) {
        float value{};
        std::memcpy(&value, source, sizeof(value));
        return value;
    }

    uint16_t bits{};
    std::memcpy(&bits, source, sizeof(bits));
    if (type == OutputType::f16) {
        _Float16 value{};
        std::memcpy(&value, &bits, sizeof(bits));
        return static_cast<float>(value);
    }

    const uint32_t expanded = static_cast<uint32_t>(bits) << 16;
    float value{};
    std::memcpy(&value, &expanded, sizeof(value));
    return value;
}

size_t batch_stride(int ld, int columns) {
    return static_cast<size_t>(ld) * columns + 8;
}

size_t matrix_batch_stride(int ld, uint64_t rows, uint64_t columns,
                           cublasLtOrder_t order) {
    return batch_stride(ld, static_cast<int>(order == CUBLASLT_ORDER_COL
                                                 ? columns : rows));
}

size_t matrix_offset(uint64_t row, uint64_t column, int ld,
                     cublasLtOrder_t order) {
    return order == CUBLASLT_ORDER_COL
        ? static_cast<size_t>(row + column * static_cast<uint64_t>(ld))
        : static_cast<size_t>(row * static_cast<uint64_t>(ld) + column);
}

cublasLtMatrixLayout_t make_layout(cudaDataType_t type, uint64_t rows,
                                   uint64_t columns, int64_t leading_dimension,
                                   int batch_count, int64_t batch_stride_elements,
                                   cublasLtOrder_t order = CUBLASLT_ORDER_COL) {
    cublasLtMatrixLayout_t layout{};
    check_blas(cublasLtMatrixLayoutCreate(&layout, type, rows, columns,
                                           leading_dimension),
               "create matrix layout");
    check_blas(cublasLtMatrixLayoutSetAttribute(
                   layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)),
               "set layout order");
    check_blas(cublasLtMatrixLayoutSetAttribute(
                   layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count,
                   sizeof(batch_count)),
               "set layout batch count");
    check_blas(cublasLtMatrixLayoutSetAttribute(
                   layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                   &batch_stride_elements, sizeof(batch_stride_elements)),
               "set layout batch stride");
    return layout;
}

struct Case {
    Fp8Format a_format;
    Fp8Format b_format;
    OutputType output_type;
    bool transpose_a;
    bool transpose_b;
    bool cancellation_case;
    bool classic_handle_case;
    bool default_scales;
    bool null_c_beta_zero;
    bool bias_epilogue;
    bool explicit_bias_type;
    cudaDataType_t bias_data_type;
    int64_t bias_batch_stride;
    cublasLtOrder_t order_a;
    cublasLtOrder_t order_b;
    cublasLtOrder_t order_cd;
    int lda;
    int ldb;
    int ldc;
    int ldd;
    size_t stride_a;
    size_t stride_b;
    size_t stride_c;
    size_t stride_d;
    std::vector<uint8_t> host_a;
    std::vector<uint8_t> host_b;
    std::vector<uint8_t> host_c;
    std::vector<uint8_t> host_bias;
    DeviceBuffer device_a;
    DeviceBuffer device_b;
    DeviceBuffer device_c;
    DeviceBuffer device_d;
    DeviceBuffer scale_a;
    DeviceBuffer scale_b;
    DeviceBuffer device_bias;
    cudaStream_t stream{};
    LtDescriptors descriptors;

    Case(Fp8Format format_a, Fp8Format format_b, OutputType type,
         bool trans_a, bool trans_b, bool cancellation = false,
         bool use_classic_handle = false, bool use_default_scales = false,
         bool use_null_c_beta_zero = false, BiasOptions bias = {})
        : a_format(format_a), b_format(format_b), output_type(type),
          transpose_a(trans_a), transpose_b(trans_b), cancellation_case(cancellation),
          classic_handle_case(use_classic_handle), default_scales(use_default_scales),
          null_c_beta_zero(use_null_c_beta_zero), bias_epilogue(bias.enabled),
          explicit_bias_type(bias.explicit_type),
          bias_data_type(bias.explicit_type ? bias.type : default_bias_type(type)),
          bias_batch_stride(bias.enabled ? bias.batch_stride : 0),
          order_a(bias.order_a), order_b(bias.order_b), order_cd(bias.order_cd),
          lda((order_a == CUBLASLT_ORDER_COL ? (trans_a ? k : m) :
                                                (trans_a ? m : k)) + 2),
          ldb((order_b == CUBLASLT_ORDER_COL ? (trans_b ? n : k) :
                                                (trans_b ? k : n)) + 2),
          ldc((order_cd == CUBLASLT_ORDER_COL ? m : n) + 2),
          ldd((order_cd == CUBLASLT_ORDER_COL ? m : n) + 2),
          stride_a(matrix_batch_stride(lda, trans_a ? k : m,
                                       trans_a ? m : k, order_a)),
          stride_b(matrix_batch_stride(ldb, trans_b ? n : k,
                                       trans_b ? k : n, order_b)),
          stride_c(matrix_batch_stride(ldc, m, n, order_cd)),
          stride_d(matrix_batch_stride(ldd, m, n, order_cd)),
          host_a(guard_bytes + batches * stride_a + guard_bytes, input_guard),
          host_b(guard_bytes + batches * stride_b + guard_bytes, input_guard),
          host_c(guard_bytes + batches * stride_c * output_width(type) + guard_bytes,
                 input_guard),
          host_bias(bias_epilogue
                        ? guard_bytes +
                              ((batches - 1) * static_cast<size_t>(bias_batch_stride) + m) *
                                  data_type_width(bias_data_type) + guard_bytes
                        : 1,
                    input_guard),
          device_a(host_a.size()), device_b(host_b.size()), device_c(host_c.size()),
          device_d(guard_bytes + batches * stride_d * output_width(type) + guard_bytes),
          scale_a(sizeof(float)), scale_b(sizeof(float)),
          device_bias(host_bias.size()) {
        initialize_inputs();
        initialize_descriptors();
    }

    ~Case() {
        if (graph_exec_)
            (void)cudaGraphExecDestroy(graph_exec_);
        if (graph_)
            (void)cudaGraphDestroy(graph_);
        if (stream)
            (void)cudaStreamDestroy(stream);
    }

    size_t a_offset(int batch, int row, int inner) const {
        const size_t base = guard_bytes + static_cast<size_t>(batch) * stride_a;
        return base + (transpose_a
            ? matrix_offset(inner, row, lda, order_a)
            : matrix_offset(row, inner, lda, order_a));
    }

    size_t b_offset(int batch, int inner, int column) const {
        const size_t base = guard_bytes + static_cast<size_t>(batch) * stride_b;
        return base + (transpose_b
            ? matrix_offset(column, inner, ldb, order_b)
            : matrix_offset(inner, column, ldb, order_b));
    }

    size_t c_offset(int batch, int row, int column) const {
        return guard_bytes + (static_cast<size_t>(batch) * stride_c +
                              matrix_offset(row, column, ldc, order_cd)) *
                   output_width(output_type);
    }

    size_t d_offset(int batch, int row, int column) const {
        return guard_bytes + (static_cast<size_t>(batch) * stride_d +
                              matrix_offset(row, column, ldd, order_cd)) *
                   output_width(output_type);
    }

    size_t bias_offset(int batch, int row) const {
        return guard_bytes +
            (static_cast<size_t>(batch) * static_cast<size_t>(bias_batch_stride) +
             static_cast<size_t>(row)) * data_type_width(bias_data_type);
    }

    void initialize_inputs() {
        for (int batch = 0; batch < batches; ++batch) {
            for (int row = 0; row < m; ++row) {
                for (int inner = 0; inner < k; ++inner) {
                    const size_t source_index =
                        static_cast<size_t>(batch * m * k + row * k + inner);
                    host_a[a_offset(batch, row, inner)] = cancellation_case
                        ? 0x7eu
                        : fp8_code(source_index * 3 + 1, a_format);
                }
            }
            for (int inner = 0; inner < k; ++inner) {
                for (int column = 0; column < n; ++column) {
                    const size_t source_index =
                        static_cast<size_t>(batch * k * n + inner * n + column);
                    host_b[b_offset(batch, inner, column)] = cancellation_case
                        ? 0x38u
                        : fp8_code(source_index * 5 + 2, b_format);
                }
            }
            for (int column = 0; column < n; ++column) {
                for (int row = 0; row < m; ++row) {
                    const float c_value = cancellation_case
                        ? 0.0f
                        : static_cast<float>((row - column) % 7) * 0.03125f;
                    store_output(host_c.data() + c_offset(batch, row, column),
                                 c_value, output_type);
                }
            }
        }

        if (bias_epilogue)
            set_bias_values(0);
        device_a.upload(host_a.data());
        device_b.upload(host_b.data());
        device_c.upload(host_c.data());
        std::vector<uint8_t> output(device_d.size(), output_guard);
        device_d.upload(output.data());
    }

    void initialize_descriptors() {
        if (classic_handle_case) {
            check_blas(cublasCreate_v2(&descriptors.classic_handle),
                       "create classic cuBLAS handle for Lt cast");
            descriptors.handle = (cublasLtHandle_t)descriptors.classic_handle;
        } else {
            check_blas(cublasLtCreate(&descriptors.handle), "create cuBLASLt handle");
        }
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                   "create nonblocking stream");
        check_blas(cublasLtMatmulDescCreate(&descriptors.operation,
                                             CUBLAS_COMPUTE_32F, CUDA_R_32F),
                   "create FP8 matrix operation");

        const cublasOperation_t trans_a = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t trans_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        check_blas(cublasLtMatmulDescSetAttribute(
                       descriptors.operation, CUBLASLT_MATMUL_DESC_TRANSA,
                       &trans_a, sizeof(trans_a)),
                   "set A transpose");
        check_blas(cublasLtMatmulDescSetAttribute(
                       descriptors.operation, CUBLASLT_MATMUL_DESC_TRANSB,
                       &trans_b, sizeof(trans_b)),
                   "set B transpose");

        const cublasLtPointerMode_t pointer_mode = CUBLASLT_POINTER_MODE_HOST;
        check_blas(cublasLtMatmulDescSetAttribute(
                       descriptors.operation, CUBLASLT_MATMUL_DESC_POINTER_MODE,
                       &pointer_mode, sizeof(pointer_mode)),
                   "set host scalar pointer mode");
        if (!default_scales) {
            const cublasLtMatmulMatrixScale_t scale_mode = scalar_scale_mode();
            check_blas(cublasLtMatmulDescSetAttribute(
                           descriptors.operation, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                           &scale_mode, sizeof(scale_mode)),
                       "set tensorwise A scale mode");
            check_blas(cublasLtMatmulDescSetAttribute(
                           descriptors.operation, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                           &scale_mode, sizeof(scale_mode)),
                       "set tensorwise B scale mode");

            device_a_scale_pointer_ = scale_a.data();
            device_b_scale_pointer_ = scale_b.data();
            check_blas(cublasLtMatmulDescSetAttribute(
                           descriptors.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                           &device_a_scale_pointer_, sizeof(device_a_scale_pointer_)),
                       "set device A scale pointer");
            check_blas(cublasLtMatmulDescSetAttribute(
                           descriptors.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                           &device_b_scale_pointer_, sizeof(device_b_scale_pointer_)),
                       "set device B scale pointer");
        }

        const uint64_t a_rows = transpose_a ? k : m;
        const uint64_t a_columns = transpose_a ? m : k;
        const uint64_t b_rows = transpose_b ? n : k;
        const uint64_t b_columns = transpose_b ? k : n;
        descriptors.a_layout = make_layout(fp8_cuda_type(a_format), a_rows, a_columns,
                                            lda, batches, stride_a, order_a);
        descriptors.b_layout = make_layout(fp8_cuda_type(b_format), b_rows, b_columns,
                                            ldb, batches, stride_b, order_b);
        descriptors.c_layout = make_layout(output_cuda_type(output_type), m, n,
                                            ldc, batches, stride_c, order_cd);
        descriptors.d_layout = make_layout(output_cuda_type(output_type), m, n,
                                            ldd, batches, stride_d, order_cd);

        if (bias_epilogue) {
            const uint32_t epilogue = CUBLASLT_EPILOGUE_BIAS;
            const void *bias_pointer =
                static_cast<uint8_t *>(device_bias.data()) + guard_bytes;
            check_blas(cublasLtMatmulDescSetAttribute(
                           descriptors.operation, CUBLASLT_MATMUL_DESC_EPILOGUE,
                           &epilogue, sizeof(epilogue)),
                       "set BIAS epilogue");
            check_blas(cublasLtMatmulDescSetAttribute(
                           descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                           &bias_pointer, sizeof(bias_pointer)),
                       "set device bias pointer");
            check_blas(cublasLtMatmulDescSetAttribute(
                           descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,
                           &bias_batch_stride, sizeof(bias_batch_stride)),
                       "set bias batch stride");
            if (explicit_bias_type) {
                const int32_t raw_bias_type = static_cast<int32_t>(bias_data_type);
                check_blas(cublasLtMatmulDescSetAttribute(
                               descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                               &raw_bias_type, sizeof(raw_bias_type)),
                           "set explicit supported bias type");
            }
        }
        check_blas(cublasLtMatmulPreferenceCreate(&descriptors.preference),
                   "create algorithm preference");
        const size_t max_workspace = 0;
        check_blas(cublasLtMatmulPreferenceSetAttribute(
                       descriptors.preference,
                       CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                       &max_workspace, sizeof(max_workspace)),
                   "set zero-workspace preference");
    }

    static cublasLtMatmulMatrixScale_t scalar_scale_mode() {
        return CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
    }

    cublasLtMatmulAlgo_t select_algorithm() const {
        cublasLtMatmulHeuristicResult_t result{};
        int returned = 0;
        check_blas(cublasLtMatmulAlgoGetHeuristic(
                       descriptors.handle, descriptors.operation,
                       descriptors.a_layout, descriptors.b_layout,
                       descriptors.c_layout, descriptors.d_layout,
                       descriptors.preference, 1, &result, &returned),
                   "query FP8 cuBLASLt heuristic");
        if (returned != 1 || result.state != CUBLAS_STATUS_SUCCESS ||
            result.workspaceSize != 0) {
            throw std::runtime_error("FP8 heuristic did not return a zero-workspace algorithm");
        }

        cublasLtMatmulHeuristicResult_t checked{};
        check_blas(cublasLtMatmulAlgoCheck(
                       descriptors.handle, descriptors.operation,
                       descriptors.a_layout, descriptors.b_layout,
                       descriptors.c_layout, descriptors.d_layout,
                       &result.algo, &checked),
                   "check selected FP8 algorithm against operand types");
        if (checked.state != CUBLAS_STATUS_SUCCESS || checked.workspaceSize != 0) {
            throw std::runtime_error("FP8 algorithm check rejected selected operand types");
        }

        uint32_t strided_batch_support = 0;
        uint32_t out_of_place_support = 0;
        uint32_t pointer_mode_mask = 0;
        size_t size_written = 0;
        check_blas(cublasLtMatmulAlgoCapGetAttribute(
                       &result.algo, CUBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT,
                       &strided_batch_support, sizeof(strided_batch_support),
                       &size_written),
                   "query FP8 strided-batch capability");
        if (size_written != sizeof(strided_batch_support) || !strided_batch_support)
            throw std::runtime_error("selected FP8 algorithm lacks strided-batch support");
        check_blas(cublasLtMatmulAlgoCapGetAttribute(
                       &result.algo, CUBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT,
                       &out_of_place_support, sizeof(out_of_place_support),
                       &size_written),
                   "query FP8 out-of-place capability");
        if (size_written != sizeof(out_of_place_support) || !out_of_place_support)
            throw std::runtime_error("selected FP8 algorithm lacks out-of-place support");
        check_blas(cublasLtMatmulAlgoCapGetAttribute(
                       &result.algo, CUBLASLT_ALGO_CAP_POINTER_MODE_MASK,
                       &pointer_mode_mask, sizeof(pointer_mode_mask), &size_written),
                   "query FP8 pointer-mode capability");
        if (size_written != sizeof(pointer_mode_mask) ||
            !(pointer_mode_mask & CUBLASLT_POINTER_MODE_MASK_HOST)) {
            throw std::runtime_error("selected FP8 algorithm lacks host pointer mode");
        }

        const uint64_t input_a_flag = a_format == Fp8Format::e4m3
            ? CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E4M3
            : CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E5M2;
        const uint64_t input_b_flag = b_format == Fp8Format::e4m3
            ? CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E4M3
            : CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E5M2;
        const uint64_t expected_numerical_flags =
            CUBLASLT_NUMERICAL_IMPL_FLAGS_FMA |
            CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F |
            input_a_flag | input_b_flag;
        uint64_t numerical_flags = 0;
        check_blas(cublasLtMatmulAlgoCapGetAttribute(
                       &result.algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                       &numerical_flags, sizeof(numerical_flags), &size_written),
                   "query FP8 numerical-implementation flags");
        if (size_written != sizeof(numerical_flags) ||
            numerical_flags != expected_numerical_flags) {
            throw std::runtime_error(
                std::string("FP8 numerical-implementation flags mismatch for ") +
                format_name(a_format) + " x " + format_name(b_format));
        }

        uint32_t epilogue_mask = 0;
        check_blas(cublasLtMatmulAlgoCapGetAttribute(
                       &result.algo, CUBLASLT_ALGO_CAP_EPILOGUE_MASK,
                       &epilogue_mask, sizeof(epilogue_mask), &size_written),
                   "query FP8 epilogue mask");
        const bool fp8_bias_supported =
            a_format != Fp8Format::e5m2 || b_format != Fp8Format::e5m2;
        const uint32_t expected_epilogue_mask =
            CUBLASLT_EPILOGUE_DEFAULT |
            (fp8_bias_supported ? CUBLASLT_EPILOGUE_BIAS : 0u);
        if (size_written != sizeof(epilogue_mask) ||
            epilogue_mask != expected_epilogue_mask) {
            throw std::runtime_error(
                std::string("FP8 epilogue mask mismatch for ") +
                format_name(a_format) + " x " + format_name(b_format));
        }
        return result.algo;
    }

    void expect_bias_heuristic_unsupported(const char *label) const {
        if (!bias_epilogue)
            throw std::runtime_error("BIAS heuristic rejection probe is misconfigured");
        cublasLtMatmulHeuristicResult_t result{};
        int returned = 0;
        const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
            descriptors.handle, descriptors.operation,
            descriptors.a_layout, descriptors.b_layout,
            descriptors.c_layout, descriptors.d_layout,
            descriptors.preference, 1, &result, &returned);
        if (status != CUBLAS_STATUS_NOT_SUPPORTED || returned != 0) {
            throw std::runtime_error(std::string(label) +
                                     " did not return NOT_SUPPORTED from heuristic");
        }
        std::vector<uint8_t> output(device_d.size());
        device_d.download(output.data());
        if (!std::all_of(output.begin(), output.end(),
                         [](uint8_t byte) { return byte == output_guard; })) {
            throw std::runtime_error(std::string(label) +
                                     " rejection modified guarded output");
        }
        std::printf("PASS FP8 BIAS heuristic rejects %s\n", label);
    }

    void expect_row_bias_unsupported() const {
        if (order_cd != CUBLASLT_ORDER_ROW)
            throw std::runtime_error("row-order BIAS rejection probe is misconfigured");
        expect_bias_heuristic_unsupported("row-major D");
    }

    void reset_output() const {
        std::vector<uint8_t> guard(device_d.size(), output_guard);
        device_d.upload(guard.data());
    }

    void set_scales(float a, float b) const {
        check_cuda(cudaMemcpy(scale_a.data(), &a, sizeof(a), cudaMemcpyHostToDevice),
                   "upload A scale");
        check_cuda(cudaMemcpy(scale_b.data(), &b, sizeof(b), cudaMemcpyHostToDevice),
                   "upload B scale");
    }

    void set_bias_values(size_t phase) {
        if (!bias_epilogue)
            return;
        std::fill(host_bias.begin(), host_bias.end(), input_guard);
        for (int batch = 0; batch < batches; ++batch) {
            if (bias_batch_stride == 0 && batch != 0)
                continue;
            for (int row = 0; row < m; ++row) {
                const float value =
                    static_cast<float>((row % 7) - 3) * 0.0625f +
                    static_cast<float>(batch) * 0.125f +
                    static_cast<float>(phase) * 0.03125f;
                const OutputType type = bias_data_type == CUDA_R_32F
                    ? OutputType::f32 : bias_data_type == CUDA_R_16F
                    ? OutputType::f16 : OutputType::bf16;
                store_output(host_bias.data() + bias_offset(batch, row), value, type);
            }
        }
        device_bias.upload(host_bias.data());
    }

    bool runs_bias_negative_probes() const {
        return bias_epilogue && explicit_bias_type &&
               a_format == Fp8Format::e5m2 && b_format == Fp8Format::e4m3 &&
               output_type == OutputType::f16 &&
               bias_data_type == CUDA_R_16F && bias_batch_stride > 0;
    }

    cublasStatus_t matmul(const cublasLtMatmulAlgo_t &algorithm) const {
        constexpr float alpha = 0.75f;
        const float beta = null_c_beta_zero ? 0.0f : -0.25f;
        return cublasLtMatmul(descriptors.handle, descriptors.operation,
                              &alpha, static_cast<uint8_t *>(device_a.data()) + guard_bytes,
                              descriptors.a_layout,
                              static_cast<uint8_t *>(device_b.data()) + guard_bytes,
                              descriptors.b_layout,
                              &beta, null_c_beta_zero ? nullptr :
                                  static_cast<uint8_t *>(device_c.data()) + guard_bytes,
                              descriptors.c_layout,
                              static_cast<uint8_t *>(device_d.data()) + guard_bytes,
                              descriptors.d_layout,
                              &algorithm, nullptr, 0, stream);
    }

    size_t bias_range_bytes() const {
        return ((batches - 1) * static_cast<size_t>(bias_batch_stride) + m) *
               data_type_width(bias_data_type);
    }

    void *valid_bias_pointer() const {
        return static_cast<uint8_t *>(device_bias.data()) + guard_bytes;
    }

    void expect_rejected_matmul(const cublasLtMatmulAlgo_t &algorithm,
                                cublasStatus_t expected_status,
                                const char *label) {
        reset_output();
        const cublasStatus_t status = matmul(algorithm);
        if (status == CUBLAS_STATUS_SUCCESS)
            check_cuda(cudaStreamSynchronize(stream), "synchronize rejected BIAS probe");
        if (status != expected_status) {
            throw std::runtime_error(std::string(label) +
                                     " returned status " +
                                     std::to_string(static_cast<int>(status)) +
                                     ", expected " +
                                     std::to_string(static_cast<int>(expected_status)));
        }
        std::vector<uint8_t> actual(device_d.size());
        device_d.download(actual.data());
        if (!std::all_of(actual.begin(), actual.end(),
                         [](uint8_t byte) { return byte == output_guard; })) {
            throw std::runtime_error(std::string(label) +
                                     " modified guarded output before rejection");
        }
    }

    void reject_bad_bias_bindings(const cublasLtMatmulAlgo_t &algorithm) {
        if (!bias_epilogue || !explicit_bias_type)
            throw std::runtime_error("invalid BIAS probes require an explicit valid bias type");

        for (const int32_t unsupported_type :
             {static_cast<int32_t>(CUDA_R_32F),
              static_cast<int32_t>(CUDA_R_16BF),
              static_cast<int32_t>(CUDA_R_8F_E4M3),
              static_cast<int32_t>(CUDA_R_8F_E5M2)}) {
            check_blas(cublasLtMatmulDescSetAttribute(
                           descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                           &unsupported_type, sizeof(unsupported_type)),
                       "set unsupported FP8 BIAS type probe");
            expect_rejected_matmul(algorithm, CUBLAS_STATUS_NOT_SUPPORTED,
                                   "reject BIAS type outside supported D-type mapping");
        }
        const int32_t valid_type = static_cast<int32_t>(bias_data_type);
        check_blas(cublasLtMatmulDescSetAttribute(
                       descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                       &valid_type, sizeof(valid_type)),
                   "restore supported FP8 BIAS type");

        DeviceBuffer short_bias(guard_bytes + bias_range_bytes() - 1);
        void *short_pointer =
            static_cast<uint8_t *>(short_bias.data()) + guard_bytes;
        check_blas(cublasLtMatmulDescSetAttribute(
                       descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                       &short_pointer, sizeof(short_pointer)),
                   "set short FP8 BIAS range");
        expect_rejected_matmul(algorithm, CUBLAS_STATUS_INVALID_VALUE,
                               "reject short FP8 BIAS range");
        const void *valid_pointer = valid_bias_pointer();
        check_blas(cublasLtMatmulDescSetAttribute(
                       descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                       &valid_pointer, sizeof(valid_pointer)),
                   "restore valid FP8 BIAS range");

        const void *alias_pointer =
            static_cast<uint8_t *>(device_d.data()) + guard_bytes;
        check_blas(cublasLtMatmulDescSetAttribute(
                       descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                       &alias_pointer, sizeof(alias_pointer)),
                   "set aliased FP8 BIAS pointer");
        expect_rejected_matmul(algorithm, CUBLAS_STATUS_INVALID_VALUE,
                               "reject FP8 BIAS/output alias");
        check_blas(cublasLtMatmulDescSetAttribute(
                       descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                       &valid_pointer, sizeof(valid_pointer)),
                   "restore valid FP8 BIAS pointer");
    }

    float host_c_value(int batch, int row, int column) const {
        return load_output(host_c.data() + c_offset(batch, row, column), output_type);
    }

    void verify(float scale_a_value, float scale_b_value, const char *label) const {
        check_cuda(cudaStreamSynchronize(stream), "synchronize FP8 matmul");
        std::vector<uint8_t> actual(device_d.size());
        device_d.download(actual.data());
        std::vector<uint8_t> actual_a(device_a.size());
        std::vector<uint8_t> actual_b(device_b.size());
        std::vector<uint8_t> actual_c(device_c.size());
        device_a.download(actual_a.data());
        device_b.download(actual_b.data());
        device_c.download(actual_c.data());
        if (actual_a != host_a || actual_b != host_b || actual_c != host_c)
            throw std::runtime_error(std::string(label) +
                                     " modified an input, bias, or separate C matrix");
        if (bias_epilogue) {
            std::vector<uint8_t> actual_bias(device_bias.size());
            device_bias.download(actual_bias.data());
            if (actual_bias != host_bias)
                throw std::runtime_error(std::string(label) + " modified the bias vector");
        }
        std::vector<bool> logical(actual.size(), false);
        constexpr float alpha = 0.75f;
        const float beta = null_c_beta_zero ? 0.0f : -0.25f;
        for (int batch = 0; batch < batches; ++batch) {
            for (int column = 0; column < n; ++column) {
                for (int row = 0; row < m; ++row) {
                    float accumulator = 0.0f;
                    for (int inner = 0; inner < k; ++inner) {
                        const float av = decode_fp8(host_a[a_offset(batch, row, inner)],
                                                     a_format);
                        const float bv = decode_fp8(host_b[b_offset(batch, inner, column)],
                                                     b_format);
                        accumulator = std::fma(av, bv, accumulator);
                    }
                    const float scaled_dot =
                        (scale_a_value * scale_b_value) * accumulator;
                    float expected = alpha * scaled_dot;
                    if (!null_c_beta_zero && beta != 0.0f)
                        expected += beta * host_c_value(batch, row, column);
                    if (bias_epilogue) {
                        expected += decode_bias_value(
                            host_bias.data() + bias_offset(batch, row),
                            bias_data_type);
                    }
                    const size_t offset = d_offset(batch, row, column);
                    const size_t width = output_width(output_type);
                    for (size_t byte = 0; byte < width; ++byte)
                        logical[offset + byte] = true;
                    const float got = load_output(actual.data() + offset, output_type);
                    float tolerance = 0.0002f + std::abs(expected) * 0.00002f;
                    if (output_type != OutputType::f32) {
                        const int exponent = std::ilogb(std::abs(expected));
                        const int mantissa_bits =
                            output_type == OutputType::f16 ? 10 : 7;
                        const float output_ulp = std::abs(expected) < 1.0e-37f
                            ? std::ldexp(1.0f, output_type == OutputType::f16 ? -24 : -133)
                            : std::ldexp(1.0f, exponent - mantissa_bits);
                        tolerance = std::max(tolerance, output_ulp * 1.01f);
                    }
                    if (!std::isfinite(got) ||
                        std::abs(got - expected) > tolerance) {
                        throw std::runtime_error(
                            std::string(label) + " numerical mismatch at batch " +
                            std::to_string(batch) + ", row " + std::to_string(row) +
                            ", column " + std::to_string(column) + ": got " +
                            std::to_string(got) + ", expected " +
                            std::to_string(expected));
                    }
                }
            }
        }

        for (size_t index = 0; index < actual.size(); ++index) {
            if (!logical[index] && actual[index] != output_guard) {
                throw std::runtime_error(std::string(label) +
                                         " modified output padding or guard bytes");
            }
        }
    }

    void reject_short_scale_pointer(const cublasLtMatmulAlgo_t &algorithm,
                                   cublasLtMatmulDescAttributes_t attribute,
                                   void *valid_pointer, const char *label) {
        DeviceBuffer short_scale(guard_bytes + 1);
        void *short_pointer =
            static_cast<uint8_t *>(short_scale.data()) + guard_bytes;
        check_blas(cublasLtMatmulDescSetAttribute(
                       descriptors.operation, attribute,
                       &short_pointer, sizeof(short_pointer)),
                   "set undersized scale pointer");
        reset_output();
        const cublasStatus_t status = matmul(algorithm);
        if (status == CUBLAS_STATUS_SUCCESS) {
            check_cuda(cudaStreamSynchronize(stream), "synchronize undersized scale probe");
            throw std::runtime_error(std::string("cuBLASLt accepted an undersized ") +
                                     label + " scale binding");
        }
        std::vector<uint8_t> actual(device_d.size());
        device_d.download(actual.data());
        if (!std::all_of(actual.begin(), actual.end(),
                         [](uint8_t byte) { return byte == output_guard; })) {
            throw std::runtime_error(std::string("undersized ") + label +
                                     " scale binding modified output");
        }
        check_blas(cublasLtMatmulDescSetAttribute(
                       descriptors.operation, attribute,
                       &valid_pointer, sizeof(valid_pointer)),
                   "restore valid scale pointer");
    }

    void run() {
        const std::array<std::array<float, 2>, 3> scales = cancellation_case
            ? std::array<std::array<float, 2>, 3>{{
                  {{std::ldexp(1.0f, 121), std::ldexp(1.0f, -121)}},
                  {{0.5f, 2.0f}},
                  {{std::ldexp(1.0f, 120), std::ldexp(1.0f, -120)}}}}
            : default_scales
            ? std::array<std::array<float, 2>, 3>{{
                  {{1.0f, 1.0f}}, {{1.0f, 1.0f}}, {{1.0f, 1.0f}}}}
            : std::array<std::array<float, 2>, 3>{{
                  {{0.5f, 2.0f}}, {{1.25f, 0.5f}}, {{2.0f, 0.25f}}}};
        if (!default_scales)
            set_scales(scales[0][0], scales[0][1]);
        const auto algorithm = select_algorithm();

        for (size_t phase = 0; phase < scales.size(); ++phase) {
            if (!default_scales)
                set_scales(scales[phase][0], scales[phase][1]);
            if (bias_epilogue)
                set_bias_values(phase);
            reset_output();
            if (phase == 0) {
                check_blas(matmul(algorithm), "direct scaled FP8 GEMM");
            } else {
                check_cuda(cudaGraphLaunch(graph_exec_, stream),
                           "launch captured scaled FP8 GEMM");
            }
            verify(scales[phase][0], scales[phase][1],
                   phase == 0 ? "direct" : "graph replay");
            if (phase == 0) {
                check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                           "begin FP8 GEMM graph capture");
                check_blas(matmul(algorithm), "capture scaled FP8 GEMM");
                check_cuda(cudaStreamEndCapture(stream, &graph_),
                           "end FP8 GEMM graph capture");
                check_cuda(cudaGraphInstantiateWithFlags(&graph_exec_, graph_, 0),
                           "instantiate FP8 GEMM graph");
            }
        }
        if (!default_scales) {
            reject_short_scale_pointer(algorithm,
                                       CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                       device_a_scale_pointer_, "A");
            reject_short_scale_pointer(algorithm,
                                       CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                       device_b_scale_pointer_, "B");
        }
        if (runs_bias_negative_probes()) {
            reject_bad_bias_bindings(algorithm);
        }
        std::printf("PASS cuBLASLt %s x %s scaled FP8 GEMM T%c %c %s, batch=%d, %s, %s, %s, %s, %s, direct execution and two CUDA Graph replays, heuristic plus mixed-type algo validation, capability queries%s%s\n",
                    format_name(a_format), format_name(b_format),
                    transpose_a ? 'T' : 'N', transpose_b ? 'T' : 'N',
                    output_name(output_type), batches,
                    default_scales ? "default unity A/B scales" : "non-unit A/B scales",
                    null_c_beta_zero ? "beta=0 with null C" : "nonzero beta with separate C/D",
                    classic_handle_case ? "cublasCreate_v2 classic-handle cast" : "cuBLASLt handle",
                    bias_epilogue ? "BIAS epilogue" : "default epilogue",
                    bias_epilogue
                        ? (explicit_bias_type ? "explicit bias type" : "default bias type")
                        : "no bias",
                    cancellation_case ? ", cancelling 2^121 and 2^-121 scales after the raw dot" : "",
                    default_scales ? " (device scale pointers omitted)" : "");
        if (bias_epilogue) {
            std::printf("  bias=%s, batch_stride=%lld elements, A/B/CD order=%d/%d/%d, invalid type/range/alias probes=%s\n",
                        data_type_name(bias_data_type),
                        static_cast<long long>(bias_batch_stride),
                        static_cast<int>(order_a), static_cast<int>(order_b),
                        static_cast<int>(order_cd),
                        runs_bias_negative_probes() ? "passed" : "not run");
        }
    }

    cudaGraph_t graph_{};
    cudaGraphExec_t graph_exec_{};
    void *device_a_scale_pointer_{};
    void *device_b_scale_pointer_{};
};

} // namespace

int main() {
    try {
        for (const auto a_format : {Fp8Format::e4m3, Fp8Format::e5m2}) {
            for (const auto b_format : {Fp8Format::e4m3, Fp8Format::e5m2}) {
                for (const auto output_type : {OutputType::f32, OutputType::f16,
                                               OutputType::bf16}) {
                    Case test(a_format, b_format, output_type, true, false);
                    test.run();
                }
            }
        }
        for (const auto output_type : {OutputType::f32, OutputType::f16,
                                       OutputType::bf16}) {
            Case test(Fp8Format::e4m3, Fp8Format::e5m2, output_type, false, true);
            test.run();
        }
        Case cancellation(Fp8Format::e4m3, Fp8Format::e4m3,
                          OutputType::f32, true, false, true);
        cancellation.run();
        Case classic_cast(Fp8Format::e4m3, Fp8Format::e5m2,
                          OutputType::f32, true, false, false, true);
        classic_cast.run();
        Case default_scales_null_c(Fp8Format::e4m3, Fp8Format::e5m2,
                                   OutputType::f32, true, false, false, false,
                                   true, true);
        default_scales_null_c.run();

        auto run_bias_case = [](Fp8Format a_format, Fp8Format b_format,
                                OutputType output_type, BiasOptions bias) {
            Case test(a_format, b_format, output_type,
                      true, false, false, false, false, false, bias);
            test.run();
        };
        auto run_bias_table_pair = [&](Fp8Format a_format, Fp8Format b_format) {
            for (const OutputType output_type :
                 {OutputType::bf16, OutputType::f16, OutputType::f32}) {
                BiasOptions defaults{};
                defaults.enabled = true;
                run_bias_case(a_format, b_format, output_type, defaults);

                const cudaDataType_t bias_type = output_type == OutputType::f32
                    ? CUDA_R_16BF : output_type == OutputType::f16
                    ? CUDA_R_16F : CUDA_R_16BF;
                BiasOptions explicit_bias{};
                explicit_bias.enabled = true;
                explicit_bias.explicit_type = true;
                explicit_bias.type = bias_type;
                explicit_bias.batch_stride = m + 3;
                const bool row_a = output_type != OutputType::f16;
                explicit_bias.order_a = row_a
                    ? CUBLASLT_ORDER_ROW : CUBLASLT_ORDER_COL;
                explicit_bias.order_b = row_a
                    ? CUBLASLT_ORDER_COL : CUBLASLT_ORDER_ROW;
                run_bias_case(a_format, b_format, output_type, explicit_bias);
            }
        };
        run_bias_table_pair(Fp8Format::e4m3, Fp8Format::e4m3);
        run_bias_table_pair(Fp8Format::e4m3, Fp8Format::e5m2);
        run_bias_table_pair(Fp8Format::e5m2, Fp8Format::e4m3);

        BiasOptions unsupported_pair_bias{};
        unsupported_pair_bias.enabled = true;
        Case unsupported_e5_e5_bias(Fp8Format::e5m2, Fp8Format::e5m2,
                                    OutputType::bf16, true, false, false, false,
                                    false, false, unsupported_pair_bias);
        unsupported_e5_e5_bias.expect_bias_heuristic_unsupported(
            "E5M2 x E5M2 input pair");

        Case row_output_bias(Fp8Format::e5m2, Fp8Format::e4m3,
                             OutputType::bf16, true, false, false, false, false,
                             false,
                             BiasOptions{true, false, CUDA_R_32F, 0,
                                         CUBLASLT_ORDER_COL, CUBLASLT_ORDER_COL,
                                         CUBLASLT_ORDER_ROW});
        row_output_bias.expect_row_bias_unsupported();
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "cuBLASLt scaled FP8 regression failed: %s\n",
                     error.what());
        return 1;
    }
}
