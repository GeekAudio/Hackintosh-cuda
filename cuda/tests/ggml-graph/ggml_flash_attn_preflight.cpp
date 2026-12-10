#include <ggml.h>
#include <ggml-backend.h>

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

constexpr int head_width = 128;
constexpr int query_heads = 32;
constexpr int kv_heads = 8;

template <typename T>
void upload(ggml_tensor *tensor, const std::vector<T> &data) {
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size() * sizeof(T));
}

bool test_attention(ggml_backend_t backend, int queries, int keys) {
    ggml_init_params params{};
    params.mem_size = 512 * 1024;
    params.no_alloc = true;
    ggml_context *ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }

    auto *q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_width, queries, query_heads);
    auto *k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_width, keys, kv_heads);
    auto *v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_width, keys, kv_heads);
    auto *mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, keys, queries);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    auto *result = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    auto *buffer = ggml_backend_supports_op(backend, result) ?
                  ggml_backend_alloc_ctx_tensors(ctx, backend) : nullptr;
    if (!buffer) {
        std::fprintf(stderr, "Flash Attention unavailable for queries=%d and keys=%d\n", queries, keys);
        ggml_free(ctx);
        return false;
    }

    std::vector<float> query(head_width * queries * query_heads);
    std::vector<ggml_fp16_t> key(head_width * keys * kv_heads), value(key.size());
    std::vector<ggml_fp16_t> bias(keys * queries);
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = 0.6f * std::sin(0.031 * i) + 0.4f * std::cos(0.091 * i);
    }
    for (size_t i = 0; i < key.size(); ++i) {
        key[i] = ggml_fp32_to_fp16(std::sin(0.009 * i) * std::cos(0.027 * i));
        value[i] = ggml_fp32_to_fp16(0.8 * std::sin(0.013 * i) + 0.2 * std::cos(0.041 * i));
    }
    for (int token = 0; token < queries; ++token) {
        for (int row = 0; row < keys; ++row) {
            bias[token * keys + row] = ggml_fp32_to_fp16(
                row <= keys / 2 + token ? 0.0f : -std::numeric_limits<float>::infinity());
        }
    }

    upload(q, query);
    upload(k, key);
    upload(v, value);
    upload(mask, bias);
    const bool computed = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    double max_error = std::numeric_limits<double>::infinity();
    if (computed) {
        std::vector<float> actual(query.size());
        ggml_backend_tensor_get(result, actual.data(), 0, actual.size() * sizeof(float));
        max_error = 0.0;
        for (int token = 0; token < queries; ++token) {
            for (int head = 0; head < query_heads; ++head) {
                const int kv_head = head / (query_heads / kv_heads);
                const auto *q_row = query.data() + (head * queries + token) * head_width;
                const auto *k_head = key.data() + kv_head * keys * head_width;
                const auto *v_head = value.data() + kv_head * keys * head_width;
                double numerator[head_width] = {};
                double denominator = 0.0;
                for (int row = 0; row <= keys / 2 + token; ++row) {
                    double dot = 0.0;
                    for (int dim = 0; dim < head_width; ++dim) {
                        dot += static_cast<double>(q_row[dim]) *
                               ggml_fp16_to_fp32(k_head[row * head_width + dim]);
                    }
                    const double probability = std::exp(dot * scale);
                    denominator += probability;
                    for (int dim = 0; dim < head_width; ++dim) {
                        numerator[dim] += probability *
                                          ggml_fp16_to_fp32(v_head[row * head_width + dim]);
                    }
                }
                for (int dim = 0; dim < head_width; ++dim) {
                    const float computed_value = actual[(token * query_heads + head) * head_width + dim];
                    const double error = std::isfinite(computed_value) ?
                        std::abs(computed_value - numerator[dim] / denominator) :
                        std::numeric_limits<double>::infinity();
                    max_error = std::max(max_error, error);
                }
            }
        }
    }
    const bool ok = max_error <= 0.002;
    std::printf("%s F16 GQA Flash Attention queries=%d keys=%d max_abs_error=%.7g\n",
                ok ? "PASS" : "FAIL", queries, keys, max_error);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <path-to-libggml-cuda-fa.so>\n", argv[0]);
        return EXIT_FAILURE;
    }
    void *library = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!library) {
        std::fprintf(stderr, "%s\n", dlerror());
        return EXIT_FAILURE;
    }
    using CudaInit = ggml_backend_t (*)(int);
    const auto init_cuda = reinterpret_cast<CudaInit>(dlsym(library, "ggml_backend_cuda_init"));
    const auto backend = init_cuda ? init_cuda(0) : nullptr;
    if (!backend) {
        dlclose(library);
        return EXIT_FAILURE;
    }
    const auto device = ggml_backend_get_device(backend);
    std::printf("Backend: %s (%s)\n", ggml_backend_name(backend), ggml_backend_dev_description(device));
    bool ok = true;
    for (const int queries : {1, 21, 64}) {
        for (const int keys : {256, 1024, 2048}) {
            ok = test_attention(backend, queries, keys) && ok;
        }
    }
    ggml_backend_free(backend);
    dlclose(library);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
