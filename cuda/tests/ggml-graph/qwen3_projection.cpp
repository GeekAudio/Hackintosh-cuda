// Differential tests against the GGUF client's pinned b12921 CUDA images.
// Capture the same original launches twice. The second upload opts into the
// new kernels. Every float, Q8_1 byte and sampled ID must agree.
#include "qwen3_greedy.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <limits>
#include <random>
#include <vector>

extern "C" CUresult nvkCudaInferenceQ4K(CUmodule);
extern "C" CUresult nvkCudaInferenceProjections(CUmodule);

static void check(bool ok, const char *label) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", label);
        std::exit(1);
    }
}
#define OK(c) check((c) == CUDA_SUCCESS, #c)
static CUstream stream;
static CUmodule q4, projections, reference, rms, quant, combine, select_image;
static std::mt19937 rng(123456);

static CUfunction function(CUmodule module, const char *name) {
    CUfunction f;
    OK(cuModuleGetFunction(&f, module, name));
    return f;
}

struct Buffer {
    CUdeviceptr ptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n) {
        OK(cuMemAlloc(&ptr, n + 64));
        OK(cuMemsetD8(ptr, 0xa5, n + 64));
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() {
        unsigned char guard[64];
        OK(cuMemcpyDtoH(guard, ptr + bytes, sizeof(guard)));
        for (auto byte : guard)
            check(byte == 0xa5, "overwritten guard");
        OK(cuMemFree(ptr));
    }
    void put(const void *data) {
        OK(cuMemcpyHtoD(ptr, data, bytes));
    }
    std::vector<unsigned char> read(size_t n = 0) const {
        std::vector<unsigned char> result(n ? n : bytes);
        OK(cuMemcpyDtoH(result.data(), ptr, result.size()));
        return result;
    }
    void clear() {
        OK(cuMemsetD8(ptr, 0xff, bytes));
    }
};

struct Graph {
    CUgraphExec exec;
    CUgraph g;
    template <class Record> Graph(Record record, bool fast) {
        OK(nvkCudaInferenceProjections(fast ? projections : nullptr));
        OK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
        record();
        OK(cuStreamEndCapture(stream, &g));
        OK(cuGraphInstantiateWithFlags(&exec, g, 0));
        OK(cuGraphUpload(exec, stream));
    }
    void run() const {
        OK(cuGraphLaunch(exec, stream));
        OK(cuStreamSynchronize(stream));
    }
    ~Graph() {
        OK(cuGraphExecDestroy(exec));
        OK(cuGraphDestroy(g));
    }
};

static void fill(Buffer &w, unsigned size) {
    std::vector<unsigned> data(w.bytes / 4);
    for (auto &word : data)
        word = rng();
    auto *raw = reinterpret_cast<unsigned char *>(data.data());
    for (size_t i = 0; i < w.bytes; i += size) {
        _Float16 scale = (int(rng() % 201) - 100) * 0.000144f;
        std::memcpy(raw + i + (size == 210 ? 208 : 0), &scale, 2);
        if (size == 36 || size == 144) {
            _Float16 other = (int(rng() % 300) - 150) * 0.00023f;
            std::memcpy(raw + i + 2, &other, 2);
        }
    }
    w.put(data.data());
}

static void mmv(int type, unsigned m, unsigned k, CUdeviceptr w, CUdeviceptr x, CUdeviceptr out,
                CUdeviceptr bias = 0) {
    const unsigned qk = type == 8 ? 32 : 256;
    unsigned stride = k / qk, ystride = k / 32, matrix = m * stride;
    uint64_t zero = 0, flags[10] = {bias, 0, 0, 0, 0, 2};
    unsigned div[3] = {0, 0, 1};
    void *args[] = {&w,  &x,      &zero,    flags, &out, &k,      div,      &stride, &ystride, &m,
                    div, &matrix, &ystride, &m,    div,  &matrix, &ystride, &m,      &zero};
    char name[220];
    std::snprintf(name, sizeof(name),
                  "_ZL13mul_mat_vec_qIL9ggml_type%dELi1ELb%dELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_"
                  "args_devicePfj5uint3jjjS7_jjjS7_jjjj",
                  type, bias != 0);
    OK(cuLaunchKernel(function(reference, name), m, 1, 1, 32, 4, 1, 0, stream, args, nullptr));
}

static void check_mmv(int type, unsigned m, unsigned k) {
    unsigned block = type == 8 ? 34 : 210;
    Buffer weights(size_t(m) * k / (type == 8 ? 32 : 256) * block), x(k / 32 * 36), out(m * 4),
        residual(m * 4);
    fill(weights, block);
    OK(cuMemsetD32(residual.ptr, 0x3d1a5789, m));
    auto issue = [&] { mmv(type, m, k, weights.ptr, x.ptr, out.ptr, k == 12288 ? residual.ptr : 0); };
    Graph base(issue, false), fast(issue, true);
    for (int i = 0; i < 4; i++) {
        fill(x, 36);
        base.run();
        auto expected = out.read();
        out.clear();
        fast.run();
        check(expected == out.read(), "matrix output mismatch");
    }
    std::printf("PASS type %d, %u x %u, four inputs\n", type, m, k);
}

static void quantize(CUdeviceptr input, CUdeviceptr dest) {
    int64_t width = 4096;
    unsigned one[3] = {1, 0, 1};
    void *args[] = {&input, &dest, &width, &width, &width, &width, &width, one, one};
    OK(cuLaunchKernel(function(quant, "_ZL13quantize_q8_1IfEvPKT_Pvxxxxxj5uint3"), 16, 1, 1, 256, 1, 1,
                      0, stream, args, nullptr));
}

static void check_kv(int type, bool alias) {
    Buffer first(1024 * 16 * (type == 12 ? 144 : 210)), second(1024 * 16 * 144), input(4096 * 4),
        q(128 * 36), l(4096), r(4096);
    fill(first, type == 12 ? 144 : 210);
    fill(second, 144);
    auto issue = [&] {
        quantize(input.ptr, q.ptr);
        mmv(type, 1024, 4096, first.ptr, q.ptr, l.ptr);
        quantize(input.ptr, q.ptr);
        mmv(12, 1024, 4096, second.ptr, q.ptr, alias ? l.ptr : r.ptr);
    };
    Graph base(issue, false), fast(issue, true);
    for (int i = 0; i < 8; i++) {
        std::vector<float> row(4096);
        for (float &v : row)
            v = float(int(rng() % 10000) - 5000) / 1000.f;
        input.put(row.data());
        base.run();
        auto a = l.read(), b = r.read();
        l.clear();
        if (!alias)
            r.clear();
        q.clear();
        fast.run();
        check(l.read() == a && r.read() == b, "paired projection mismatch");
    }
    std::printf("PASS K/V, first type %d, alias %d\n", type, alias);
}

// Use one output allocation for the attention partials and the Q8_1
// scratch, as in the real graph. Verify the rest of the partials too.
static void check_row(unsigned partitions) {
    constexpr size_t bytes = 4096 * 4;
    Buffer input(bytes * std::max(1u, partitions)), weights(bytes), out(bytes), q(128 * 36);
    CUdeviceptr dest = partitions ? input.ptr : q.ptr;
    auto issue = [&] {
        if (partitions) {
            void *a[] = {&input.ptr, &weights.ptr, &out.ptr, &partitions};
            auto kernel = function(combine, "_ZL26flash_attn_combine_resultsILi128EEvPKfPK6float2Pfi");
            OK(cuLaunchKernel(kernel, 1, 32, 1, 128, 1, 1, partitions * 8, stream, a, nullptr));
        } else {
            unsigned div[3] = {1, 12, 4096}, unit[3] = {1, 0, 1}, none[3] = {};
            int64_t width = 4096, zero = 0;
            float eps = 1e-6f, scale = 1;
            void *a[] = {&input.ptr,   &out.ptr, &width, unit,   unit, &width, &width, &width, &eps,
                         &weights.ptr, &width,   &width, &width, div,  unit,   unit,   unit,   &zero,
                         &zero,        &zero,    &zero,  none,   none, none,   none,   &scale};
            auto kernel = function(rms, "_ZL12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_"
                                        "iiixxxfPKfxxx5uint3S6_S6_S6_PKT6_xxxS6_S6_S6_S6_f");
            OK(cuLaunchKernel(kernel, 1, 1, 1, 1024, 1, 1, 128, stream, a, nullptr));
        }
        quantize(out.ptr, dest);
    };
    Graph base(issue, false), fast(issue, true);
    std::normal_distribution<float> normal(0, 1);
    std::vector<float> row(input.bytes / 4), scale(4096);
    for (int i = 0; i < 256; i++) {
        for (auto &v : row)
            v = i == 0 ? 0.f : normal(rng) * (i % 4 ? 1.f : 0.0005f);
        for (auto &v : scale)
            v = normal(rng);
        for (unsigned j = 0; j < 32 * partitions; j++) {
            scale[2 * j] *= 5.f;
            scale[2 * j + 1] = i == 0 ? 0.f : std::fabs(scale[2 * j + 1]) * 10.f;
        }
        weights.put(scale.data());
        input.put(row.data());
        base.run();
        auto a = out.read(), b = partitions ? input.read() : q.read();
        out.clear();
        q.clear();
        input.put(row.data());
        fast.run();
        check(a == out.read(), "F32 row mismatch");
        check(b == (partitions ? input.read() : q.read()), "Q8_1 or scratch mismatch");
    }
    // Disable the second logical node after a fused upload. The producer
    // must still run and the scratch destination must remain unchanged.
    size_t count = 2;
    CUgraphNode nodes[2] = {};
    OK(cuGraphGetNodes(fast.g, nodes, &count));
    check(count == 2, "unexpected row graph size");
    OK(cuGraphNodeSetEnabled(fast.exec, nodes[1], 0));
    input.put(row.data());
    q.clear();
    auto normalized = out.read();
    auto original = partitions ? input.read() : q.read();
    out.clear();
    fast.run();
    check(out.read() == normalized, "disabled producer");
    check((partitions ? input.read() : q.read()) == original, "disabled quantizer wrote output");
    OK(cuGraphNodeSetEnabled(fast.exec, nodes[1], 1));
    fast.run();
    check(out.read() == normalized && (partitions ? input.read() : q.read()) != original,
          "re-enabled quantizer failed");
    std::printf("PASS 256 rows, partitions %u\n", partitions);
}

static void check_greedy() {
    int64_t width = 151936;
    Buffer row(width * 4), token(4);
    std::vector<float> values(width);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto issue = [&] {
        void *a[] = {&row.ptr, &token.ptr, &width};
        OK(cuLaunchKernel(function(select_image, "_ZL10argmax_f32PKfPix"), 1, 1, 1, 1024, 1, 1, 0,
                          stream, a, nullptr));
    };
    Graph fast(issue, true);
    for (int i = 0; i < 100; i++) {
        if (i < 3)
            std::fill(values.begin(), values.end(), i == 0 ? -inf : i == 1 ? -0.f : nan);
        else {
            for (float &v : values)
                v = float(int(rng() % 1024) - 512);
            values[rng() % width] = nan;
            if (i % 3 == 0)
                values[0] = nan;
            if (i % 3 == 1)
                values[width - 1] = values[rng() % width] = inf;
            if (i % 3 == 2)
                values[width - 1] = 9999.f;
        }
        row.put(values.data());
        token.clear();
        if (i & 1)
            fast.run();
        else {
            issue();
            OK(cuStreamSynchronize(stream));
        }
        int got = -1;
        OK(cuMemcpyDtoH(&got, token.ptr, 4));
        check(got == qwen3_greedy_id(values.data(), int(width)), "first maximum selection");
    }
    puts("PASS direct and captured greedy selection, ties, signed zero, infinity and NaN");
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    CUcontext ctx;
    OK(cuInit(0));
    OK(cuDevicePrimaryCtxRetain(&ctx, 0));
    OK(cuCtxSetCurrent(ctx));
    OK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    OK(cuModuleLoad(&q4, argv[1]));
    OK(cuModuleLoad(&projections, argv[2]));
    OK(cuModuleLoad(&reference, "mmvq.cubin"));
    OK(cuModuleLoad(&rms, "norm.cubin"));
    OK(cuModuleLoad(&quant, "quant.cubin"));
    OK(cuModuleLoad(&combine, "combine.cubin"));
    OK(cuModuleLoad(&select_image, "arg.cubin"));
    OK(nvkCudaInferenceQ4K(q4));
    check(nvkCudaInferenceProjections(q4) == CUDA_ERROR_INVALID_IMAGE, "wrong image accepted");
    check_mmv(14, 1024, 4096);
    check_mmv(14, 4096, 12288);
    check_mmv(8, 151936, 4096);
    check_mmv(8, 1024, 4096); // unsupported output shape
    check_kv(12, false);
    check_kv(14, false);
    check_kv(14, true);
    check_row(0);
    check_row(2);
    check_row(4);
    check_greedy();
    OK(nvkCudaInferenceProjections(nullptr));
    OK(nvkCudaInferenceQ4K(nullptr));
    for (auto m : {q4, projections, reference, rms, quant, combine, select_image})
        OK(cuModuleUnload(m));
    OK(cuStreamDestroy(stream));
    OK(cuDevicePrimaryCtxRelease(0));
}
