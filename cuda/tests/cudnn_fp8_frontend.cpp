// Exercise NVIDIA cuDNN Frontend with FP8 cache values converted to FP32 before GEMM.
#include <cuda_runtime_api.h>
#if defined(__has_include)
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#define NVK_CUDNN_HAS_CUDA_FP8_VENDOR 1
#endif
#endif
#ifndef NVK_CUDNN_HAS_CUDA_FP8_VENDOR
#define NVK_CUDNN_HAS_CUDA_FP8_VENDOR 0
#endif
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

// Independent CPU oracle: enumerate the representable positive encodings and
// choose the nearest finite value, with ties resolved by the encoding LSB.
// This intentionally does not reuse the device conversion's bit arithmetic.
uint8_t encode_fp8_reference(float value, bool e4m3) {
    const uint8_t sign = std::signbit(value) ? 0x80u : 0u;
    const double magnitude = std::fabs(static_cast<double>(value));
    uint8_t best = 0;
    double best_distance = std::numeric_limits<double>::infinity();

    for (unsigned candidate = 0; candidate < 0x80u; ++candidate) {
        const float decoded = decode_fp8(static_cast<uint8_t>(candidate), e4m3);
        if (!std::isfinite(decoded))
            continue;
        const double distance = std::fabs(magnitude - static_cast<double>(decoded));
        if (distance < best_distance ||
            (distance == best_distance && (candidate & 1u) == 0u && (best & 1u))) {
            best = static_cast<uint8_t>(candidate);
            best_distance = distance;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

#if NVK_CUDNN_HAS_CUDA_FP8_VENDOR
std::vector<uint32_t> make_vendor_oracle_patterns() {
    std::vector<uint32_t> patterns;
    patterns.reserve(327680);
    for (uint32_t high = 0; high < 65536; ++high) {
        for (uint32_t low : {0u, 32767u, 32768u, 65535u})
            patterns.push_back((high << 16) | low);
    }

    uint32_t state = 0xe32068abu;
    for (unsigned i = 0; i < 65536; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        patterns.push_back(state);
    }
    return patterns;
}
#endif

void run_vendor_fp8_conversion_oracle() {
#if NVK_CUDNN_HAS_CUDA_FP8_VENDOR
    const std::vector<uint32_t> patterns = make_vendor_oracle_patterns();
    const int64_t count = static_cast<int64_t>(patterns.size());

    fe::graph::Graph graph;
    graph.set_compute_data_type(fe::DataType_t::FLOAT)
         .set_io_data_type(fe::DataType_t::FLOAT)
         .set_intermediate_data_type(fe::DataType_t::FLOAT);
    auto source = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("vendor_oracle_fp32_source")
        .set_dim({1, 1, count})
        .set_stride({count, count, 1})
        .set_data_type(fe::DataType_t::FLOAT));
    auto cast_to_fp8 = [&](const char *name, fe::DataType_t type) {
        auto output = graph.pointwise(
            source,
            fe::graph::Pointwise_attributes()
                .set_name(name)
                .set_mode(fe::PointwiseMode_t::IDENTITY));
        output->set_output(true)
              .set_data_type(type)
              .set_dim({1, 1, count})
              .set_stride({count, count, 1});
        return output;
    };
    auto e4m3 = cast_to_fp8("vendor_oracle_e4m3", fe::DataType_t::FP8_E4M3);
    auto e5m2 = cast_to_fp8("vendor_oracle_e5m2", fe::DataType_t::FP8_E5M2);

    check(graph.validate());
    Handle handle;
    check(graph.build_operation_graph(handle.get()));
    check(graph.create_execution_plans({fe::HeurMode_t::A}));
    check(graph.check_support());
    check(graph.build_plans(fe::BuildPlanPolicy_t::HEURISTICS_CHOICE));

    int64_t workspace_bytes = 0;
    check(graph.get_workspace_size(workspace_bytes));
    if (workspace_bytes < 0)
        throw std::runtime_error("negative vendor-oracle workspace size");

    const size_t source_bytes = patterns.size() * sizeof(patterns[0]);
    const size_t output_bytes = patterns.size();
    const std::vector<uint8_t> source_before = [&] {
        std::vector<uint8_t> bytes(guard_bytes + source_bytes + guard_bytes,
                                   guard_pattern);
        std::memcpy(bytes.data() + guard_bytes, patterns.data(), source_bytes);
        return bytes;
    }();
    const std::vector<uint8_t> output_guards(
        guard_bytes + output_bytes + guard_bytes, guard_pattern);

    DeviceBuffer device_source(source_before.size());
    DeviceBuffer device_e4m3(output_guards.size());
    DeviceBuffer device_e5m2(output_guards.size());
    DeviceBuffer workspace(std::max<size_t>(1, static_cast<size_t>(workspace_bytes)));
    check(cudaMemcpy(device_source.get(), source_before.data(), source_before.size(),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(device_e4m3.get(), output_guards.data(), output_guards.size(),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(device_e5m2.get(), output_guards.data(), output_guards.size(),
                     cudaMemcpyHostToDevice));

    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {source, static_cast<uint8_t *>(device_source.get()) + guard_bytes},
        {e4m3, static_cast<uint8_t *>(device_e4m3.get()) + guard_bytes},
        {e5m2, static_cast<uint8_t *>(device_e5m2.get()) + guard_bytes},
    };
    check(graph.execute(handle.get(), bindings, workspace.get()));

    std::vector<uint8_t> source_after(source_before.size());
    std::vector<uint8_t> e4m3_after(output_guards.size());
    std::vector<uint8_t> e5m2_after(output_guards.size());
    check(cudaMemcpy(source_after.data(), device_source.get(), source_after.size(),
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(e4m3_after.data(), device_e4m3.get(), e4m3_after.size(),
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(e5m2_after.data(), device_e5m2.get(), e5m2_after.size(),
                     cudaMemcpyDeviceToHost));
    if (source_after != source_before)
        throw std::runtime_error("vendor-oracle FP32 source was modified");

    auto guards_unchanged = [](const std::vector<uint8_t> &before,
                               const std::vector<uint8_t> &after) {
        return before.size() == after.size() &&
               std::equal(before.begin(), before.begin() + guard_bytes, after.begin()) &&
               std::equal(before.end() - guard_bytes, before.end(),
                          after.end() - guard_bytes);
    };
    if (!guards_unchanged(output_guards, e4m3_after) ||
        !guards_unchanged(output_guards, e5m2_after))
        throw std::runtime_error("vendor-oracle FP8 output overwrote a guard");

    const std::array<std::vector<uint8_t> *, 2> results{&e4m3_after, &e5m2_after};
    for (int format = 0; format < 2; ++format) {
        const __nv_fp8_interpretation_t interpretation =
            format ? __NV_E5M2 : __NV_E4M3;
        const char *label = format ? "E5M2" : "E4M3";
        const auto &result = *results[format];
        for (size_t i = 0; i < patterns.size(); ++i) {
            float value = 0.0f;
            std::memcpy(&value, &patterns[i], sizeof(value));
            const uint8_t expected = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(value, __NV_SATFINITE, interpretation));
            const uint8_t actual = result[guard_bytes + i];
            if (expected != actual) {
                std::fprintf(stderr,
                             "CUDA vendor FP8 %s mismatch at %zu: input bits 0x%08x, "
                             "result 0x%02x, vendor 0x%02x\n",
                             label, i, patterns[i], actual, expected);
                throw std::runtime_error("vendor FP8 cast bytes differ from CUDA header oracle");
            }
        }
        std::printf("PASS official CUDA __nv_cvt_float_to_fp8 %s, %zu FP32 patterns "
                    "match exact graph output bytes\n",
                    label, patterns.size());
    }
#else
    std::printf("SKIP CUDA __nv_cvt_float_to_fp8 vendor oracle: <cuda_fp8.h> not available\n");
#endif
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

void run_round_trip_projection(fe::DataType_t fp8_type, bool e4m3,
                               const char *label) {
    fe::graph::Graph graph;
    graph.set_io_data_type(fe::DataType_t::FLOAT)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);

    auto fp32_source = graph.tensor(fe::graph::Tensor_attributes()
        .set_name(std::string(label) + "_fp32_source")
        .set_dim({batch, rows, input_features})
        .set_stride({rows * input_features, input_features, 1})
        .set_data_type(fe::DataType_t::FLOAT));

    auto fp8_cache = graph.pointwise(
        fp32_source,
        fe::graph::Pointwise_attributes()
            .set_name(std::string(label) + "_fp32_to_fp8")
            .set_mode(fe::PointwiseMode_t::IDENTITY));
    fp8_cache->set_output(true)
             .set_dim({batch, rows, input_features})
             .set_stride({rows * input_features, input_features, 1})
             .set_data_type(fp8_type);

    auto fp32_restored = graph.pointwise(
        fp8_cache,
        fe::graph::Pointwise_attributes()
            .set_name(std::string(label) + "_fp8_to_fp32_round_trip")
            .set_mode(fe::PointwiseMode_t::IDENTITY));
    fp32_restored->set_output(true)
                 .set_dim({batch, rows, input_features})
                 .set_stride({rows * input_features, input_features, 1})
                 .set_data_type(fe::DataType_t::FLOAT);

    auto weights = graph.tensor(fe::graph::Tensor_attributes()
        .set_name(std::string(label) + "_round_trip_weights")
        .set_dim({batch, input_features, output_features})
        .set_stride({input_features * output_features, output_features, 1})
        .set_data_type(fe::DataType_t::FLOAT));

    auto output_tensor = graph.matmul(
        fp32_restored, weights,
        fe::graph::Matmul_attributes()
            .set_name(std::string(label) + "_round_trip_fp32_projection")
            .set_compute_data_type(fe::DataType_t::FLOAT));
    output_tensor->set_output(true)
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

    const uint8_t one_bits = e4m3 ? 0x38u : 0x3cu;
    const float one = decode_fp8(one_bits, e4m3);
    const float next = decode_fp8(static_cast<uint8_t>(one_bits + 1u), e4m3);
    const float after_next = decode_fp8(static_cast<uint8_t>(one_bits + 2u), e4m3);
    const float tie_even = (one + next) * 0.5f;
    const float tie_odd_to_even = (next + after_next) * 0.5f;
    const float min_subnormal = decode_fp8(0x01u, e4m3);
    const float max_finite = decode_fp8(e4m3 ? 0x7eu : 0x7bu, e4m3);
    const std::array<float, 16> pattern{
        0.0f, -0.0f, min_subnormal, -min_subnormal,
        min_subnormal * 0.5f, -min_subnormal * 0.5f,
        min_subnormal * 1.5f, -min_subnormal * 1.5f,
        1.0f, -1.0f, 0.333f, -0.333f,
        std::nextafter(tie_even, -INFINITY), tie_even,
        std::nextafter(tie_even, INFINITY), tie_odd_to_even,
    };
    std::array<float, input_count> source_values{};
    std::array<uint8_t, input_count> expected_encoded{};
    std::array<float, input_count> expected_restored{};
    std::array<float, weight_count> host_weights{};
    std::array<float, output_count> output{};
    for (size_t i = 0; i < source_values.size(); ++i) {
        source_values[i] = pattern[i % pattern.size()];
        expected_encoded[i] = encode_fp8_reference(source_values[i], e4m3);
        expected_restored[i] = decode_fp8(expected_encoded[i], e4m3);
    }
    // Include each format's upper finite range without relying on overflow
    // policy, which differs across FP8 APIs.
    source_values[input_count - 2] = max_finite;
    source_values[input_count - 1] = -max_finite;
    expected_encoded[input_count - 2] = encode_fp8_reference(max_finite, e4m3);
    expected_encoded[input_count - 1] = encode_fp8_reference(-max_finite, e4m3);
    expected_restored[input_count - 2] = decode_fp8(expected_encoded[input_count - 2], e4m3);
    expected_restored[input_count - 1] = decode_fp8(expected_encoded[input_count - 1], e4m3);
    for (size_t i = 0; i < host_weights.size(); ++i)
        host_weights[i] = static_cast<float>(static_cast<int>((i * 3) % 11) - 5) * 0.125f;

    DeviceBuffer d_source(guard_bytes + sizeof(source_values) + guard_bytes);
    DeviceBuffer d_encoded(guard_bytes + expected_encoded.size() + guard_bytes);
    DeviceBuffer d_restored(guard_bytes + sizeof(expected_restored) + guard_bytes);
    DeviceBuffer d_weights(guard_bytes + sizeof(host_weights) + guard_bytes);
    DeviceBuffer d_output(guard_bytes + sizeof(output) + guard_bytes);
    DeviceBuffer d_workspace(std::max<size_t>(1, static_cast<size_t>(workspace_bytes)));

    auto make_guarded = [](const void *data, size_t size) {
        std::vector<uint8_t> result(guard_bytes + size + guard_bytes, guard_pattern);
        std::memcpy(result.data() + guard_bytes, data, size);
        return result;
    };
    const auto source_before = make_guarded(source_values.data(), sizeof(source_values));
    const auto weights_before = make_guarded(host_weights.data(), sizeof(host_weights));
    const auto encoded_guards = std::vector<uint8_t>(
        guard_bytes + expected_encoded.size() + guard_bytes, guard_pattern);
    const auto restored_guards = std::vector<uint8_t>(
        guard_bytes + sizeof(expected_restored) + guard_bytes, guard_pattern);
    const auto output_guards = std::vector<uint8_t>(
        guard_bytes + sizeof(output) + guard_bytes, guard_pattern);
    check(cudaMemcpy(d_source.get(), source_before.data(), source_before.size(),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_encoded.get(), encoded_guards.data(), encoded_guards.size(),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_restored.get(), restored_guards.data(), restored_guards.size(),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_weights.get(), weights_before.data(), weights_before.size(),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_output.get(), output_guards.data(), output_guards.size(),
                     cudaMemcpyHostToDevice));

    std::unordered_map<std::shared_ptr<fe::graph::Tensor_attributes>, void *> bindings{
        {fp32_source, static_cast<uint8_t *>(d_source.get()) + guard_bytes},
        {fp8_cache, static_cast<uint8_t *>(d_encoded.get()) + guard_bytes},
        {fp32_restored, static_cast<uint8_t *>(d_restored.get()) + guard_bytes},
        {weights, static_cast<uint8_t *>(d_weights.get()) + guard_bytes},
        {output_tensor, static_cast<uint8_t *>(d_output.get()) + guard_bytes},
    };
    check(graph.execute(handle.get(), bindings, d_workspace.get()));

    std::vector<uint8_t> source_after(source_before.size());
    std::vector<uint8_t> encoded_after(encoded_guards.size());
    std::vector<uint8_t> restored_after(restored_guards.size());
    std::vector<uint8_t> weights_after(weights_before.size());
    std::vector<uint8_t> output_after(output_guards.size());
    check(cudaMemcpy(source_after.data(), d_source.get(), source_after.size(),
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(encoded_after.data(), d_encoded.get(), encoded_after.size(),
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(restored_after.data(), d_restored.get(), restored_after.size(),
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(weights_after.data(), d_weights.get(), weights_after.size(),
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(output_after.data(), d_output.get(), output_after.size(),
                     cudaMemcpyDeviceToHost));

    if (source_after != source_before || weights_after != weights_before)
        throw std::runtime_error("FP32 source or projection weights were modified");
    auto guards_unchanged = [](const std::vector<uint8_t> &before,
                               const std::vector<uint8_t> &after) {
        return before.size() == after.size() &&
               std::equal(before.begin(), before.begin() + guard_bytes, after.begin()) &&
               std::equal(before.end() - guard_bytes, before.end(),
                          after.end() - guard_bytes);
    };
    if (!guards_unchanged(encoded_guards, encoded_after) ||
        !guards_unchanged(restored_guards, restored_after) ||
        !guards_unchanged(output_guards, output_after))
        throw std::runtime_error("FP32/FP8 round-trip or projection overwrote a guard");

    for (size_t i = 0; i < expected_encoded.size(); ++i) {
        const uint8_t actual_encoded = encoded_after[guard_bytes + i];
        float actual_restored = 0.0f;
        std::memcpy(&actual_restored,
                    restored_after.data() + guard_bytes + i * sizeof(float),
                    sizeof(actual_restored));
        const float expected = expected_restored[i];
        if (actual_encoded != expected_encoded[i] || actual_restored != expected ||
            (expected == 0.0f && std::signbit(actual_restored) != std::signbit(expected))) {
            std::fprintf(stderr,
                         "%s round-trip[%zu]: encoded 0x%02x (expected 0x%02x), "
                         "restored %.9g (expected %.9g)\n",
                         label, i, actual_encoded, expected_encoded[i],
                         actual_restored, expected);
            throw std::runtime_error("FP32-to-FP8-to-FP32 pointwise reference mismatch");
        }
    }

    std::memcpy(output.data(), output_after.data() + guard_bytes, sizeof(output));
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t m = 0; m < rows; ++m) {
            for (int64_t n = 0; n < output_features; ++n) {
                float expected = 0.0f;
                for (int64_t k = 0; k < input_features; ++k) {
                    const size_t x_index = static_cast<size_t>(
                        (b * rows + m) * input_features + k);
                    const size_t w_index = static_cast<size_t>(
                        (b * input_features + k) * output_features + n);
                    expected += expected_restored[x_index] * host_weights[w_index];
                }
                const size_t y_index = static_cast<size_t>(
                    (b * rows + m) * output_features + n);
                const float tolerance = 1e-5f + 2e-5f * std::fabs(expected);
                if (!std::isfinite(output[y_index]) ||
                    std::fabs(output[y_index] - expected) > tolerance) {
                    std::fprintf(stderr,
                                 "%s round-trip GEMM[%zu] = %.9g, expected %.9g\n",
                                 label, y_index, output[y_index], expected);
                    throw std::runtime_error("FP8 round-trip FP32 projection reference mismatch");
                }
            }
        }
    }

    std::printf("PASS NVIDIA Frontend %s FP32-to-FP8-to-FP32 IDENTITY then batched "
                "FP32 MATMUL, %zu independently encoded values, %zu projected outputs, "
                "guards and CPU reference\n",
                label, expected_encoded.size(), output.size());
}

void run_fp8_sdpa_architecture_gate() {
    int device = 0;
    check(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device));
    if (properties.major >= 9) {
        std::printf("SKIP NVIDIA Frontend Graph::sdpa_fp8 Hopper gate: actual device %s "
                    "is compute capability %d.%d; native-capable devices need a plan test\n",
                    properties.name, properties.major, properties.minor);
        return;
    }

    fe::graph::Graph graph;
    graph.set_io_data_type(fe::DataType_t::FP8_E4M3)
         .set_intermediate_data_type(fe::DataType_t::FLOAT)
         .set_compute_data_type(fe::DataType_t::FLOAT);

    auto q = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("fp8_gate_q")
        .set_dim({1, 32, 1, 128})
        .set_stride({4096, 128, 128, 1}));
    auto k = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("fp8_gate_k_pages")
        .set_dim({4, 8, 4, 128})
        .set_stride({4096, 512, 128, 1}));
    auto v = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("fp8_gate_v_pages")
        .set_dim({4, 8, 4, 128})
        .set_stride({4096, 512, 128, 1}));
    auto kv_lengths = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("fp8_gate_kv_lengths")
        .set_data_type(fe::DataType_t::INT32)
        .set_dim({1, 1, 1, 1})
        .set_stride({1, 1, 1, 1}));
    auto q_lengths = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("fp8_gate_q_lengths")
        .set_data_type(fe::DataType_t::INT32)
        .set_dim({1, 1, 1, 1})
        .set_stride({1, 1, 1, 1}));
    auto page_k = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("fp8_gate_k_page_table")
        .set_data_type(fe::DataType_t::INT32)
        .set_dim({1, 1, 2, 1})
        .set_stride({2, 2, 1, 1}));
    auto page_v = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("fp8_gate_v_page_table")
        .set_data_type(fe::DataType_t::INT32)
        .set_dim({1, 1, 2, 1})
        .set_stride({2, 2, 1, 1}));
    auto scalar = graph.tensor(fe::graph::Tensor_attributes()
        .set_name("fp8_gate_scalar")
        .set_data_type(fe::DataType_t::FLOAT)
        .set_dim({1, 1, 1, 1})
        .set_stride({1, 1, 1, 1}));
    auto descale_q = graph.tensor_like(scalar, "fp8_gate_descale_q");
    auto descale_k = graph.tensor_like(scalar, "fp8_gate_descale_k");
    auto descale_v = graph.tensor_like(scalar, "fp8_gate_descale_v");
    auto descale_s = graph.tensor_like(scalar, "fp8_gate_descale_s");
    auto scale_s = graph.tensor_like(scalar, "fp8_gate_scale_s");
    auto scale_o = graph.tensor_like(scalar, "fp8_gate_scale_o");

    auto attributes = fe::graph::SDPA_fp8_attributes()
        .set_name("fp8_paged_sdpa_architecture_gate")
        .set_generate_stats(false)
        .set_implementation(fe::AttentionImplementation_t::UNIFIED)
        .set_padding_mask(true)
        .set_seq_len_q(q_lengths)
        .set_seq_len_kv(kv_lengths)
        .set_paged_attention_k_table(page_k)
        .set_paged_attention_v_table(page_v)
        .set_paged_attention_max_seq_len_kv(8)
        .set_attn_scale(1.0f);
    auto outputs = graph.sdpa_fp8(q, k, v, descale_q, descale_k, descale_v,
                                  descale_s, scale_s, scale_o, attributes);
    outputs[0]->set_output(true)
               .set_dim({1, 32, 1, 128})
               .set_stride({4096, 128, 128, 1});
    outputs[2]->set_output(true)
               .set_data_type(fe::DataType_t::FLOAT)
               .set_dim({1, 1, 1, 1})
               .set_stride({1, 1, 1, 1});
    outputs[3]->set_output(true)
               .set_data_type(fe::DataType_t::FLOAT)
               .set_dim({1, 1, 1, 1})
               .set_stride({1, 1, 1, 1});

    fe::error_t validation = graph.validate();
    if (!validation.is_bad())
        throw std::runtime_error("official FP8 SDPA unexpectedly validated below SM90");
    const std::string diagnostic = validation.get_message();
    constexpr char architecture_error[] =
        "only supported on Hopper architecture and newer";
    if (diagnostic.find(architecture_error) == std::string::npos) {
        std::fprintf(stderr,
                     "NVIDIA Frontend Graph::sdpa_fp8 rejected actual device %s "
                     "(compute capability %d.%d) for an unrelated reason: %s\n",
                     properties.name, properties.major, properties.minor,
                     diagnostic.c_str());
        throw std::runtime_error("FP8 SDPA did not reach the expected architecture gate");
    }
    std::printf("PASS NVIDIA Frontend Graph::sdpa_fp8 validate on actual device %s "
                "(compute capability %d.%d): %s\n",
                properties.name, properties.major, properties.minor,
                diagnostic.c_str());
}

} // namespace

int main() {
    try {
        open_libraries();
        run_vendor_fp8_conversion_oracle();
        run_fp8_sdpa_architecture_gate();
        run_projection(fe::DataType_t::FP8_E4M3, true, "FP8_E4M3");
        run_projection(fe::DataType_t::FP8_E5M2, false, "FP8_E5M2");
        run_round_trip_projection(fe::DataType_t::FP8_E4M3, true, "FP8_E4M3");
        run_round_trip_projection(fe::DataType_t::FP8_E5M2, false, "FP8_E5M2");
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
