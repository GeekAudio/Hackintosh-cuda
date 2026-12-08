// Exercise NVIDIA cuDNN Frontend with FP8 cache values converted to FP32 before GEMM.
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <dlfcn.h>
#define NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING
#include <cudnn_frontend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace cudnn_frontend {
void *cudnn_dlhandle = nullptr;
}

namespace {
namespace fe = cudnn_frontend;
constexpr int64_t batch = 2;
constexpr int64_t rows = 3;
constexpr int64_t input_features = 4;
constexpr int64_t output_features = 3;
constexpr size_t input_count = batch * rows * input_features;
constexpr size_t weight_count = batch * input_features * output_features;
constexpr size_t output_count = batch * rows * output_features;
constexpr size_t guard_bytes = 32;
constexpr uint8_t guard_pattern = 0xa5;

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void check(cudnnStatus_t status) {
    if (status != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(cudnnGetErrorString(status));
}

void check(fe::error_t status) {
    if (status.is_bad())
        throw std::runtime_error(status.get_message());
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t bytes) {
        check(cudaMalloc(&data_, bytes));
    }
    ~DeviceBuffer() {
        if (data_)
            cudaFree(data_);
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    void *get() const { return data_; }

private:
    void *data_ = nullptr;
};

class Handle {
public:
    Handle() { check(cudnnCreate(&value_)); }
    ~Handle() {
        if (value_)
            cudnnDestroy(value_);
    }
    cudnnHandle_t get() const { return value_; }

private:
    cudnnHandle_t value_{};
};

void open_libraries() {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void *>(&cudaRuntimeGetVersion), &info) ||
        setenv("CUDNN_FRONTEND_CUDART_LIB_NAME", info.dli_fname, 0) != 0)
        throw std::runtime_error("could not select the linked CUDA Runtime");

    if (!dladdr(reinterpret_cast<const void *>(&cudnnCreate), &info) ||
        !(fe::cudnn_dlhandle = dlopen(info.dli_fname, RTLD_NOW)))
        throw std::runtime_error("could not load the linked cuDNN library");
}

float decode_fp8(uint8_t bits, bool e4m3) {
    const bool negative = (bits & 0x80u) != 0;
    const unsigned exponent_bits = e4m3 ? 4u : 5u;
    const unsigned mantissa_bits = e4m3 ? 3u : 2u;
    const unsigned exponent_mask = (1u << exponent_bits) - 1u;
    const unsigned mantissa_mask = (1u << mantissa_bits) - 1u;
    const unsigned exponent = (bits >> mantissa_bits) & exponent_mask;
    const unsigned mantissa = bits & mantissa_mask;
    const unsigned bias = e4m3 ? 7u : 15u;

    if (exponent == 0 && mantissa == 0)
        return negative ? -0.0f : 0.0f;
    if (exponent == 0) {
        const int scale = 1 - static_cast<int>(bias) -
                          static_cast<int>(mantissa_bits);
        const float value = std::ldexp(static_cast<float>(mantissa), scale);
        return negative ? -value : value;
    }
    if (e4m3 && exponent == exponent_mask && mantissa == mantissa_mask)
        return std::numeric_limits<float>::quiet_NaN();
    if (!e4m3 && exponent == exponent_mask) {
        if (mantissa == 0)
            return negative ? -INFINITY : INFINITY;
        return std::numeric_limits<float>::quiet_NaN();
    }

    const float significand = 1.0f +
        static_cast<float>(mantissa) / static_cast<float>(1u << mantissa_bits);
    const float value = std::ldexp(significand,
                                   static_cast<int>(exponent) -
                                       static_cast<int>(bias));
    return negative ? -value : value;
}

void initialize_fp8(std::array<uint8_t, input_count> &values, bool e4m3) {
    const std::array<uint8_t, 12> e4m3_values{
        0x00, 0x80, 0x01, 0x81, 0x38, 0xb8,
        0x40, 0xc0, 0x5e, 0xde, 0x31, 0xb1,
    };
    const std::array<uint8_t, 12> e5m2_values{
        0x00, 0x80, 0x01, 0x81, 0x3c, 0xbc,
        0x40, 0xc0, 0x7b, 0xfb, 0x34, 0xb4,
    };
    const auto &pattern = e4m3 ? e4m3_values : e5m2_values;
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = pattern[i % pattern.size()];
}

void run_projection(fe::DataType_t input_type, bool e4m3, const char *label) {
    fe::graph::Graph graph;
    graph.set_io_data_type(fe::DataType_t::FLOAT)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);

    auto fp8_x = graph.tensor(fe::graph::Tensor_attributes()
        .set_name(std::string(label) + "_fp8_input")
        .set_dim({batch, rows, input_features})
        .set_stride({rows * input_features, input_features, 1})
        .set_data_type(input_type));

    auto fp32_x = graph.pointwise(
        fp8_x,
        fe::graph::Pointwise_attributes()
            .set_name(std::string(label) + "_fp8_to_fp32")
            .set_mode(fe::PointwiseMode_t::IDENTITY));
    fp32_x->set_output(true)
          .set_dim({batch, rows, input_features})
          .set_stride({rows * input_features, input_features, 1})
          .set_data_type(fe::DataType_t::FLOAT);

    auto weights = graph.tensor(fe::graph::Tensor_attributes()
        .set_name(std::string(label) + "_weights")
        .set_dim({batch, input_features, output_features})
        .set_stride({input_features * output_features, output_features, 1})
        .set_data_type(fe::DataType_t::FLOAT));

    auto fp32_y = graph.matmul(
        fp32_x, weights,
        fe::graph::Matmul_attributes()
            .set_name(std::string(label) + "_fp32_projection")
            .set_compute_data_type(fe::DataType_t::FLOAT));
    fp32_y->set_output(true)
          .set_dim({batch, rows, output_features})
          .set_stride({rows * output_features, output_features, 1})
          .set_data_type(fe::DataType_t::FLOAT);

    check(graph.validate());

    Handle handle;
    check(graph.build_operation_graph(handle.get()));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.check_support());
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));

    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if (workspace_bytes < 0)
        throw std::runtime_error("negative workspace size");

    std::array<uint8_t, input_count> fp8_values{};
    initialize_fp8(fp8_values, e4m3);
    std::array<float, weight_count> host_weights{};
    std::array<float, input_count> expected_fp32_input{};
    std::array<float, output_count> output{};
    for (size_t i = 0; i < host_weights.size(); ++i)
        host_weights[i] = static_cast<float>(static_cast<int>((i * 3) % 11) - 5) * 0.125f;
    for (size_t i = 0; i < fp8_values.size(); ++i)
        expected_fp32_input[i] = decode_fp8(fp8_values[i], e4m3);

    DeviceBuffer d_fp8_x(guard_bytes + fp8_values.size() + guard_bytes);
    DeviceBuffer d_weights(guard_bytes + sizeof(host_weights) + guard_bytes);
    DeviceBuffer d_fp32_x(guard_bytes + sizeof(expected_fp32_input) + guard_bytes);
    DeviceBuffer d_fp32_y(guard_bytes + sizeof(output) + guard_bytes);
    DeviceBuffer d_workspace(std::max<size_t>(1, static_cast<size_t>(workspace_bytes)));

    std::vector<uint8_t> guarded_fp8(guard_bytes + fp8_values.size() + guard_bytes,
                                     guard_pattern);
    std::copy(fp8_values.begin(), fp8_values.end(),
              guarded_fp8.begin() + guard_bytes);
    std::vector<uint8_t> guarded_weights(guard_bytes + sizeof(host_weights) + guard_bytes,
                                         guard_pattern);
    std::memcpy(guarded_weights.data() + guard_bytes, host_weights.data(),
                sizeof(host_weights));
    const std::vector<uint8_t> conversion_guards(
        guard_bytes + sizeof(expected_fp32_input) + guard_bytes, guard_pattern);
    const std::vector<uint8_t> product_guards(
        guard_bytes + sizeof(output) + guard_bytes, guard_pattern);
    check(cudaMemcpy(d_fp8_x.get(), guarded_fp8.data(), guarded_fp8.size(),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_weights.get(), guarded_weights.data(), guarded_weights.size(),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_fp32_x.get(), conversion_guards.data(), conversion_guards.size(),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_fp32_y.get(), product_guards.data(), product_guards.size(),
                     cudaMemcpyHostToDevice));

    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {fp8_x, static_cast<uint8_t *>(d_fp8_x.get()) + guard_bytes},
        {weights, static_cast<uint8_t *>(d_weights.get()) + guard_bytes},
        {fp32_x, static_cast<uint8_t *>(d_fp32_x.get()) + guard_bytes},
        {fp32_y, static_cast<uint8_t *>(d_fp32_y.get()) + guard_bytes},
    };
    check(graph.execute(handle.get(), bindings, d_workspace.get()));

    std::vector<uint8_t> guarded_fp8_after(guarded_fp8.size());
    std::vector<uint8_t> guarded_weights_after(guarded_weights.size());
    std::vector<uint8_t> guarded_converted(conversion_guards.size());
    std::vector<uint8_t> guarded_output(product_guards.size());
    check(cudaMemcpy(guarded_fp8_after.data(), d_fp8_x.get(), guarded_fp8_after.size(),
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(guarded_weights_after.data(), d_weights.get(), guarded_weights_after.size(),
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(guarded_converted.data(), d_fp32_x.get(), guarded_converted.size(),
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(guarded_output.data(), d_fp32_y.get(), guarded_output.size(),
                     cudaMemcpyDeviceToHost));
    if (guarded_fp8_after != guarded_fp8 || guarded_weights_after != guarded_weights)
        throw std::runtime_error("FP8 input or FP32 weights were modified");
    if (!std::equal(conversion_guards.begin(), conversion_guards.begin() + guard_bytes,
                    guarded_converted.begin()) ||
        !std::equal(conversion_guards.end() - guard_bytes, conversion_guards.end(),
                    guarded_converted.end() - guard_bytes) ||
        !std::equal(product_guards.begin(), product_guards.begin() + guard_bytes,
                    guarded_output.begin()) ||
        !std::equal(product_guards.end() - guard_bytes, product_guards.end(),
                    guarded_output.end() - guard_bytes))
        throw std::runtime_error("FP8 conversion or FP32 GEMM overwrote a guard");

    std::memcpy(output.data(), guarded_output.data() + guard_bytes, sizeof(output));

    for (size_t i = 0; i < expected_fp32_input.size(); ++i) {
        float actual = 0.0f;
        std::memcpy(&actual, guarded_converted.data() + guard_bytes + i * sizeof(float),
                    sizeof(actual));
        const float expected = decode_fp8(fp8_values[i], e4m3);
        if (actual != expected ||
            (expected == 0.0f && std::signbit(actual) != std::signbit(expected))) {
            std::fprintf(stderr, "%s conversion[%zu] = %.9g, expected %.9g\n",
                         label, i, actual, expected);
            throw std::runtime_error("FP8-to-FP32 pointwise conversion mismatch");
        }
    }
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t m = 0; m < rows; ++m) {
            for (int64_t n = 0; n < output_features; ++n) {
                float expected = 0.0f;
                for (int64_t k = 0; k < input_features; ++k) {
                    const size_t x_index = static_cast<size_t>(
                        (b * rows + m) * input_features + k);
                    const size_t w_index = static_cast<size_t>(
                        (b * input_features + k) * output_features + n);
                    expected += decode_fp8(fp8_values[x_index], e4m3) *
                                host_weights[w_index];
                }
                const size_t y_index = static_cast<size_t>(
                    (b * rows + m) * output_features + n);
                const float tolerance = 1e-5f + 2e-5f * std::fabs(expected);
                if (!std::isfinite(output[y_index]) ||
                    std::fabs(output[y_index] - expected) > tolerance) {
                    std::fprintf(stderr,
                                 "%s GEMM[%zu] = %.9g, expected %.9g\n",
                                 label, y_index, output[y_index], expected);
                    throw std::runtime_error("FP32 projection CPU reference mismatch");
                }
            }
        }
    }

    std::printf("PASS NVIDIA Frontend %s IDENTITY FP8-to-FP32 then batched FP32 MATMUL, "
                "%zu converted values, %zu projected outputs, guard bytes and CPU reference\n",
                label, expected_fp32_input.size(), output.size());
}

} // namespace

int main() {
    try {
        open_libraries();
        run_projection(fe::DataType_t::FP8_E4M3, true, "FP8_E4M3");
        run_projection(fe::DataType_t::FP8_E5M2, false, "FP8_E5M2");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "cuDNN Frontend FP8 cast and projection failed: %s\n",
                     error.what());
        if (fe::cudnn_dlhandle) {
            dlclose(fe::cudnn_dlhandle);
            fe::cudnn_dlhandle = nullptr;
        }
        return 1;
    }
    if (fe::cudnn_dlhandle) {
        dlclose(fe::cudnn_dlhandle);
        fe::cudnn_dlhandle = nullptr;
    }
    return 0;
}
