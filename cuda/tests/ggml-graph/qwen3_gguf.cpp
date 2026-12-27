// Qwen3 GGUF inference with explicit CUDA device selection and fresh prompt evaluation.
// Requires matching llama.cpp b12921 headers, host libraries and a native FA plugin.
#ifdef NVK_QWEN_INFERENCE_ENTRY
#include "va-entry.h"
#endif
#include "qwen3_greedy.h"
#include <llama.h>
#include <cuda.h>
#include <dlfcn.h>
#include <pthread.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static void require(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr, "qwen3-gguf: %s\n", message);
        std::exit(1);
    }
}

static void decode(llama_context *ctx, llama_batch_ext *batch, const llama_token *ids, int n, int offset) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n; ++i) {
        int j = llama_batch_ext_add_token(batch, 0, ids[i]);
        llama_pos pos = offset + i;
        require(j >= 0 && llama_batch_ext_set_pos(batch, j, &pos) &&
                llama_batch_ext_set_output_logits(batch, j, i == n - 1), "invalid batch");
    }
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
}

// The b12921 backend sampler interface permits returning only token IDs.
// No processors are used by this client; one output per sequence is needed.
static llama_sampler *device_greedy_sampler() {
    static llama_sampler_i iface = [] {
        llama_sampler_i table{};
        table.name = [](const llama_sampler *) { return "qwen3_greedy"; };
        table.apply = [](llama_sampler *, llama_token_data_array *row) {
            row->selected = 0;
            for (size_t i = 1; i < row->size; ++i)
                if (row->data[i].logit > row->data[row->selected].logit)
                    row->selected = i;
        };
        table.backend_init = [](llama_sampler *, ggml_backend_buffer_type_t buffer, uint32_t n) {
            return n == 1 && ggml_backend_buft_get_device(buffer) == ggml_backend_dev_by_name("CUDA0");
        };
        table.backend_apply = [](llama_sampler *, ggml_context *ctx, ggml_cgraph *, llama_sampler_data *data) {
            auto *logits = ggml_reshape_1d(ctx, data->logits, ggml_nelements(data->logits));
            data->sampled = ggml_argmax(ctx, logits);
            ggml_set_name(data->sampled, "qwen3_greedy_id");
            data->logits = nullptr;
        };
        return table;
    }();
    auto *chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    auto *sampler = llama_sampler_init(&iface, nullptr);
    require(chain && sampler, "cannot create device greedy sampler");
    llama_sampler_chain_add(chain, sampler);
    return chain;
}

struct ModuleSetup {
    CUcontext context;
    unsigned loaded;
    using Resolve = unsigned (*)(const char *, size_t);
    Resolve resolve;

    static void *preload(void *opaque) {
        auto &job = *static_cast<ModuleSetup *>(opaque);
        // Hints select the b12921 images used by this workload. They never
        // change which module or entry point a host stub resolves to.
        static constexpr struct { const char *prefix; size_t bytes; } hints[] = {
            {"_ZL10k_get_rows", 630248},
            {"_ZL12rms_norm_f32", 667680},
            {"_ZL17quantize_mmq_q8_1", 200352},
            {"_ZL9mul_mat_qIL9ggml_type12E", 3944352},
            {"_ZL9mul_mat_qIL9ggml_type14E", 4440480},
            {"_ZL21rms_norm_mul_rope_f32", 1190400},
            {"_ZL10k_set_rows", 275112},
            {"_ZL18flash_attn_ext_vecILi128ELi1EL9ggml_type1ELS0_1", 914224},
            {"_ZL26flash_attn_combine_resultsILi128E", 914992},
            {"_ZL11k_bin_bcast", 1133992},
            {"_ZL13mul_mat_q_few", 1405920},
            {"_ZL21unary_gated_op_kernel", 810296},
            {"_ZL13mul_mat_vec_qIL9ggml_type12E", 5372192},
            {"_ZL7pad_f32", 10664},
            {"_ZL10argmax_f32", 8032}
        };
        if (cuCtxPushCurrent(job.context) == CUDA_SUCCESS) {
            for (const auto &hint : hints)
                job.loaded += job.resolve(hint.prefix, hint.bytes);
            CUcontext previous = nullptr;
            require(cuCtxPopCurrent(&previous) == CUDA_SUCCESS && previous == job.context,
                    "cannot leave module preparation context");
        }
        return nullptr;
    }
};

int main(int argc, char **argv) {
#ifdef NVK_QWEN_INFERENCE_ENTRY
    if (nvk_inference_va_entry(argv)) return 1;
#endif
    if (argc != 7) {
        std::fprintf(stderr, "usage: qwen3-gguf CPU_PLUGIN CUDA_PLUGIN GGUF USER_PROMPT TOKEN_LIMIT REQUESTS\n");
        return 2;
    }
    const int limit = std::atoi(argv[5]), requests = std::atoi(argv[6]);
    require(limit >= 1 && limit < 2048 && requests >= 1, "invalid request size");
    const auto begin = Clock::now();
    require(cuInit(0) == CUDA_SUCCESS, "cuInit failed");
    require(ggml_backend_load(argv[1]) && ggml_backend_load(argv[2]), "could not load ggml plugin");
    llama_backend_init();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("CUDA0"), nullptr};
    require(devices[0] != nullptr, "no CUDA0 device");
    std::fprintf(stderr, "CUDA0: %s\n", ggml_backend_dev_description(devices[0]));
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 99;
    using KV = CUresult (*)(unsigned, size_t);
    auto kv = reinterpret_cast<KV>(dlsym(RTLD_DEFAULT, "nvkCudaInferenceKV"));
    const char *strict = std::getenv("NVK_CUDA_REQUIRE_DEVICE_LOCAL");
    const char *projection_image = std::getenv("NVK_CUDA_PROJECTION_IMAGE");
    const bool projections_requested = projection_image && strict && !std::strcmp(strict, "1") &&
                                       std::getenv("NVK_CUDA_Q4K_IMAGE");
    // b12921 normally leaves token_embd.weight in a CPU-mapped buffer
    // even at 37/37. In strict mode place every weight on the CUDA device.
    const llama_model_tensor_buft_override all_weights[] = {
        {".*", ggml_backend_dev_buffer_type(devices[0])}, {nullptr, nullptr}
    };
    if (strict && !std::strcmp(strict, "1")) {
        require(kv != nullptr, "the loaded CUDA driver does not support strict KV residency");
        require(all_weights[0].buft != nullptr, "CUDA device has no native buffer type");
        mp.tensor_buft_overrides = all_weights;
    }
    constexpr int context_length = 2048;
    // K and V, 36 layers, eight KV heads of width 128, FP16.
    constexpr size_t kv_bytes = 2ull * 36 * context_length * 8 * 128 * sizeof(uint16_t);
    if (kv) {
        CUcontext primary = nullptr;
        require(cuDevicePrimaryCtxRetain(&primary, 0) == CUDA_SUCCESS &&
                cuCtxPushCurrent(primary) == CUDA_SUCCESS, "cannot enter CUDA primary context");
        require(kv(0, kv_bytes) == CUDA_SUCCESS, "cannot reserve device-local Qwen3 KV storage");
        if (projections_requested) {
            // b12921 Qwen3-8B, one requested output, 64-token microbatch.
            // An unclaimed reservation is released at the end of context creation.
            constexpr size_t workspace = 13896064;
            require(kv(3, workspace) == CUDA_SUCCESS, "cannot reserve Qwen3 compute workspace");
            // Reserve all three simultaneously live GGML pool allocations
            // for the largest prefill microbatch. Smaller rows use the same pool.
            for (size_t capacity : {319488u, 2339840u, 2339840u})
                require(kv(4, capacity) == CUDA_SUCCESS, "cannot reserve prefill scratch in VRAM");
        }
        std::fprintf(stderr, "Qwen3 KV: reserved %zu bytes in VRAM before weights\n", kv_bytes);
    }
    ModuleSetup setup{};
    pthread_t worker{};
    bool preparing = false;
    void *runtime = nullptr;
    const char *preload = std::getenv("NVK_QWEN_PRELOAD");
    if (projections_requested && (!preload || std::strcmp(preload, "0") != 0)) {
        runtime = dlopen("libcudart_nvk.dylib", RTLD_LAZY | RTLD_NOLOAD);
        setup.resolve = reinterpret_cast<ModuleSetup::Resolve>(
            dlsym(runtime ? runtime : RTLD_DEFAULT, "nvkCudaPreloadRegisteredModule"));
        if (setup.resolve && cuCtxGetCurrent(&setup.context) == CUDA_SUCCESS && setup.context)
            preparing = pthread_create(&worker, nullptr, ModuleSetup::preload, &setup) == 0;
    }
    auto *model = llama_model_load_from_file(argv[3], mp);
    if (preparing) {
        require(pthread_join(worker, nullptr) == 0, "module preparation failed");
        std::fprintf(stderr, "Qwen3 decode: prepared %u CUDA modules during loading\n", setup.loaded);
    }
    if (runtime) dlclose(runtime);
    char arch[64] = {};
    require(model && llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0 &&
            std::strcmp(arch, "qwen3") == 0 && llama_model_n_layer(model) == 36 &&
            llama_model_n_embd(model) == 4096 && llama_model_n_head(model) == 32,
            "Qwen3-8B model required");
    auto cp = llama_context_default_params();
    cp.n_ctx = context_length;
    cp.n_batch = 128;
    cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = true;
    const auto *vocab = llama_model_get_vocab(model);
    const int width = llama_vocab_n_tokens(vocab);
    const bool gpu_select = projections_requested && width == 151936;
    llama_sampler_seq_config cfg{0, gpu_select ? device_greedy_sampler() : nullptr};
    if (cfg.sampler) {
        // decode() requests logits for the last input position only.
        cp.n_outputs_max_per_seq = 1;
        cp.n_outputs_max = 1;
        cp.samplers = &cfg;
        cp.n_samplers = 1;
    }
    if (kv) require(kv(1, 0) == CUDA_SUCCESS, "cannot arm KV handoff");
    auto *ctx = llama_init_from_model(model, cp);
    require(ctx, "cannot create context");
    if (kv) {
        const CUresult ready = kv(gpu_select ? 5 : 2, 0);
        require(ready != CUDA_ERROR_OUT_OF_MEMORY, "insufficient free VRAM for GPU commands before prefill");
        require(ready == CUDA_SUCCESS, "unexpected KV or workspace allocation layout");
        std::fprintf(stderr, "Qwen3 KV: bound %zu bytes in VRAM\n", kv_bytes);
    }
    std::string chat = "<|im_start|>user\n" + std::string(argv[4]) +
                       "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::vector<llama_token> ids(cp.n_ctx);
    int n = llama_tokenize(vocab, chat.data(), int(chat.size()), ids.data(), int(ids.size()), false, true);
    require(n > 0 && n + limit <= int(cp.n_ctx), "invalid token count");
    auto *batch = llama_batch_ext_init(ctx);
    using Bind = CUresult (*)(CUmodule);
    CUmodule specialized = nullptr;
    auto bind = reinterpret_cast<Bind>(dlsym(RTLD_DEFAULT, "nvkCudaInferenceQ4K"));
    if (const char *path = std::getenv("NVK_CUDA_Q4K_IMAGE")) {
        require(bind && cuModuleLoad(&specialized, path) == CUDA_SUCCESS &&
                bind(specialized) == CUDA_SUCCESS, "cannot bind the Q4_K kernels");
    }
    CUmodule projections = nullptr;
    auto bind_projections = reinterpret_cast<Bind>(dlsym(RTLD_DEFAULT, "nvkCudaInferenceProjections"));
    if (cfg.sampler) {
        require(bind_projections && cuModuleLoad(&projections, projection_image) == CUDA_SUCCESS &&
                bind_projections(projections) == CUDA_SUCCESS, "cannot bind projection kernels");
        std::fprintf(stderr, "Qwen3 decode: sm_86 projections and GPU greedy selection enabled\n");
    }
    auto *greedy = llama_sampler_init_greedy();
    require(batch && greedy, "batch or sampler creation failed");
    // This client uses a single greedy sampler and no logits processors.
    // Keep llama's full sampling path for other profiles and the A/B baseline.
    auto sample = [&]() -> llama_token {
        if (cfg.sampler) {
            auto id = llama_get_sampled_token_ith(ctx, -1);
            require(id >= 0 && id < width, "expected one device token");
            return id;
        }
        if (!specialized) return llama_sampler_sample(greedy, ctx, -1);
        const float *row = llama_get_logits_ith(ctx, -1);
        require(row && width > 0, "missing dense logits");
        return qwen3_greedy_id(row, width);
    };
    llama_synchronize(ctx);
    double load = std::chrono::duration<double>(Clock::now() - begin).count();
    std::printf("LOAD %.6f\nPROMPT", load);
    for (int i = 0; i < n; ++i) std::printf(" %d", ids[i]);
    std::printf("\n");
    std::fflush(stdout);
    std::vector<llama_token> reference;
    for (int r = 0; r < requests; ++r) {
        std::vector<llama_token> output;
        output.reserve(limit);
        auto start = Clock::now();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_sampler_reset(cfg.sampler ? cfg.sampler : greedy);
        for (int off = 0; off < n; off += int(cp.n_batch))
            decode(ctx, batch, ids.data() + off, std::min(int(cp.n_batch), n - off), off);
        auto token = sample();
        if (!r && gpu_select)
            require(kv(2, 0) == CUDA_SUCCESS, "cannot finish prefill scratch handoff");
        double first = std::chrono::duration<double>(Clock::now() - start).count();
        for (;;) {
            output.push_back(token);
            if (int(output.size()) == limit || llama_vocab_is_eog(vocab, token)) break;
            decode(ctx, batch, &token, 1, n + int(output.size()) - 1);
            token = sample();
        }
        llama_synchronize(ctx);
        double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        std::printf("RUN %d %.6f %.6f %.3f\nIDS", r, seconds, first, output.size() / seconds);
        for (auto id : output) std::printf(" %d", id);
        std::printf("\n");
        std::fflush(stdout);
        if (!r) reference = output;
        require(output == reference, "token IDs changed on repeated generation");
    }
    std::string answer;
    for (auto id : reference) {
        if (llama_vocab_is_eog(vocab, id)) break;
        char buf[1024];
        int size = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
        require(size >= 0, "invalid token piece");
        answer.append(buf, size);
    }
    std::printf("OUTPUT %s\n", answer.c_str());
    llama_sampler_free(greedy);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    if (cfg.sampler) llama_sampler_free(cfg.sampler);
    if (projections)
        require(bind_projections(nullptr) == CUDA_SUCCESS && cuModuleUnload(projections) == CUDA_SUCCESS,
                "cannot unload projection kernels");
    if (specialized)
        require(bind(nullptr) == CUDA_SUCCESS && cuModuleUnload(specialized) == CUDA_SUCCESS,
                "cannot unload the Q4_K kernels");
    llama_model_free(model);
    llama_backend_free();
    if (kv) {
        CUcontext previous;
        require(cuCtxPopCurrent(&previous) == CUDA_SUCCESS &&
                cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS, "cannot release CUDA primary context");
    }
}
