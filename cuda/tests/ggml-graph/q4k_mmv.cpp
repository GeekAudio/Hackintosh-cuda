// Differential test against the matching b12921 sm_86 MMVQ image.
// Both passes capture the original entry. Only the second binds the sidecar.
// Compare every FP32 result including the sign of zero.
#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
extern "C" CUresult nvkCudaInferenceQ4K(CUmodule);

#define OK(c)                                                                                          \
    do {                                                                                               \
        int rc = (c);                                                                                  \
        if (rc) {                                                                                      \
            printf("FAIL %s %d\n", #c, rc);                                                            \
            exit(1);                                                                                   \
        }                                                                                              \
    } while (0)
struct Fusion {
    uint64_t bias, gate, gatebias, scale, gs;
    unsigned op, limit;
    uint64_t shared[4];
};
struct Args {
    uint64_t x, y, gate, out, bias;
};
CUmodule m, m0;
CUstream st;
std::mt19937 rng(123456);
CUdeviceptr makebuf(size_t words, bool q4) {
    std::vector<unsigned> a(words);
    for (auto &v : a)
        v = rng();
    for (size_t k = 0; k < words; k += q4 ? 36 : 9) {
        auto pack = [](float x) {
            _Float16 h = x;
            unsigned short r;
            memcpy(&r, &h, 2);
            return unsigned(r);
        };
        a[k] = pack((rng() % 200 + 1) / 10000.f) | (pack((rng() % 300 + 1) / 5000.f) << 16);
    }
    CUdeviceptr ptr;
    OK(cuMemAlloc(&ptr, words * 4));
    OK(cuMemcpyHtoD(ptr, a.data(), words * 4));
    return ptr;
}
void run(unsigned M, unsigned K, int fuse) {
    const bool gate = fuse == 2;
    unsigned stride = K / 256, ystride = K / 32;
    const size_t words = size_t(M) * stride * 36;
    Args p = {makebuf(words, true), makebuf(ystride * 9, false), gate ? makebuf(words, true) : 0, 0, 0};
    OK(cuMemAlloc(&p.out, 4 * M));
    if (fuse == 1) {
        OK(cuMemAlloc(&p.bias, 4 * M));
        OK(cuMemsetD32(p.bias, 0x3e36a782, M));
    }
    Fusion fusion = {p.bias, p.gate, 0, 0, 0, 2, 0, {}};
    uint64_t zero = 0;
    unsigned a[3] = {0, 0, 1}, mx = M * stride;
    void *arg[] = {&p.x, &p.y, &zero,    &fusion, &p.out, &K,  a,        &stride, &ystride, &M,
                   a,    &mx,  &ystride, &M,      a,      &mx, &ystride, &M,      &zero};
    CUfunction f0;
    char name[240];
    snprintf(name, 240,
             "_ZL13mul_mat_vec_qIL9ggml_type12ELi1ELb%dELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_"
             "devicePfj5uint3jjjS7_jjjS7_jjjj",
             !!fuse);
    OK(cuModuleGetFunction(&f0, m0, name));
    CUgraphExec exec[2];
    std::vector<float> out[2];
    unsigned repeats = 32;
    for (int k = 0; k < 2; k++) {
        OK(nvkCudaInferenceQ4K(k ? m : nullptr));
        CUgraph g;
        OK(cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_GLOBAL));
        for (unsigned i = 0; i < repeats; i++) {
            OK(cuLaunchKernel(f0, M, 1, 1, 32, 4, 1, 0, st, arg, nullptr));
        }
        OK(cuStreamEndCapture(st, &g));
        OK(cuGraphInstantiateWithFlags(&exec[k], g, 0));
        OK(cuGraphUpload(exec[k], st));
        OK(cuGraphDestroy(g));
        OK(cuGraphLaunch(exec[k], st));
        OK(cuStreamSynchronize(st));
        out[k].resize(M);
        OK(cuMemcpyDtoH(out[k].data(), p.out, M * 4));
        OK(cuMemsetD32(p.out, 0x7fc00000, M));
    }
    int bad = 0;
    float maxerr = 0;
    for (unsigned i = 0; i < M; i++)
        if (!std::isfinite(out[0][i]) || std::memcmp(&out[0][i], &out[1][i], sizeof(float)) != 0) {
            if (!bad)
                printf("first %u: %.9g vs %.9g ", i, out[0][i], out[1][i]);
            bad++;
            maxerr = std::max(maxerr, std::fabs(out[0][i] - out[1][i]));
        }
    double times[2][11];
    for (int i = 0; i < 11; i++)
        for (int j = 0; j < 2; j++) {
            int k = (i + j) % 2;
            auto t = std::chrono::steady_clock::now();
            OK(cuGraphLaunch(exec[k], st));
            OK(cuStreamSynchronize(st));
            times[k][i] =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t)
                    .count() /
                repeats;
        }
    for (int k = 0; k < 2; k++) {
        std::sort(times[k], times[k] + 11);
        OK(cuGraphExecDestroy(exec[k]));
    }
    printf("m=%u k=%u f=%d mismatches=%d maxerr=%g old=%.2f new=%.2f ratio=%.3f\n", M, K, fuse, bad,
           maxerr, times[0][5], times[1][5], times[0][5] / times[1][5]);
    fflush(stdout);
    if (bad)
        std::exit(1);
    for (auto ptr : {p.x, p.y, p.out, p.gate, p.bias})
        if (ptr)
            OK(cuMemFree(ptr));
}
int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s b12921-mmvq.cubin q4k_mmv.sm_86.cubin\n", argv[0]);
        return 2;
    }
    CUcontext ctx;
    OK(cuInit(0));
    OK(cuDevicePrimaryCtxRetain(&ctx, 0));
    OK(cuCtxSetCurrent(ctx));
    OK(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING));
    OK(cuModuleLoad(&m0, argv[1]));
    OK(cuModuleLoad(&m, argv[2]));
    run(4096, 4096, 0);
    run(4096, 4096, 1);
    run(12288, 4096, 2);
    run(4096, 12288, 1);
    run(1024, 4096, 0);
    // Unsupported row count must remain on the original MMVQ kernel.
    run(2048, 4096, 0);
    OK(nvkCudaInferenceQ4K(nullptr));
    OK(cuModuleUnload(m));
    OK(cuModuleUnload(m0));
    OK(cuStreamDestroy(st));
    OK(cuDevicePrimaryCtxRelease(0));
    return 0;
}
