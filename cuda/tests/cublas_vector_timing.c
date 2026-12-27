/* Time the public column-major cuBLAS path used by dense FP16 projections. */
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

#define OK(call) do { int rc = (int)(call); if (rc) { \
    fprintf(stderr, "%s returned %d\n", #call, rc); exit(1); \
} } while (0)

static uint64_t now(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts))
        exit(1);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static void measure(cublasHandle_t handle, cublasHandle_t baseline,
                    cudaStream_t stream, int m, int n, int k)
{
    const float alpha = 1.0f, beta = 0.0f;
    const size_t span = (size_t)m * n;
    const size_t elements = (size_t)m * k;
    const int repeats = m > 65536 ? 4 : n == 1 ? 32 : 8;
    _Float16 *a, *b, *c;
    _Float16 *data = malloc(elements * sizeof(*data));
    if (!data || elements < span + 2 || elements < (size_t)n * k)
        exit(1);
    OK(cudaMalloc((void **)&a, elements * sizeof(*a)));
    OK(cudaMalloc((void **)&b, (size_t)n * k * sizeof(*b)));
    OK(cudaMalloc((void **)&c, (span + 2) * sizeof(*c)));
    for (size_t i = 0; i < elements; ++i)
        data[i] = (_Float16)0.25f;
    OK(cudaMemcpy(a, data, elements * sizeof(*a), cudaMemcpyHostToDevice));
    OK(cudaMemcpy(b, data, (size_t)n * k * sizeof(*b), cudaMemcpyHostToDevice));
    OK(cudaMemcpy(c, data, (span + 2) * sizeof(*c), cudaMemcpyHostToDevice));
    for (int sample = -1; sample < 7; ++sample) {
        for (int pass = 0; pass < (baseline ? 2 : 1); ++pass) {
            const int use_baseline = baseline && ((sample + 1 + pass) % 2);
            cublasHandle_t selected = use_baseline ? baseline : handle;
            OK(cudaMemsetAsync(c + 1, 0xff, span * sizeof(*c), stream));
            OK(cudaStreamSynchronize(stream));
            const uint64_t begin = now();
            for (int i = 0; i < repeats; ++i)
                OK(cublasGemmEx(selected, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha,
                                a, CUDA_R_16F, k, b, CUDA_R_16F, k, &beta,
                                c + 1, CUDA_R_16F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            OK(cudaStreamSynchronize(stream));
            const uint64_t elapsed = now() - begin;
            OK(cudaMemcpy(data, c, (span + 2) * sizeof(*c), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < span + 2; ++i) {
                float expected = i == 0 || i == span + 1 ? 0.25f : (float)k / 16;
                if ((float)data[i] != expected) {
                    fprintf(stderr, "m=%d n=%d k=%d output[%zu]=%g expected %g\n",
                            m, n, k, i, (double)data[i], expected);
                    exit(1);
                }
            }
            if (sample >= 0 && baseline)
                printf("%s,", use_baseline ? "baseline" : "auto");
            if (sample >= 0)
                printf("%d,%d,%d,%d,%d,%.3f\n", m,n,k,sample,repeats,elapsed / (1000.0 * repeats));
        }
    }
    OK(cudaFree(c));
    OK(cudaFree(b));
    OK(cudaFree(a));
    free(data);
}

int main(int argc, char **argv)
{
    const int compare = argc == 2 && !strcmp(argv[1], "--compare-prefill");
    if (argc != 1 && !compare) {
        fprintf(stderr, "usage: %s [--compare-prefill]\n", argv[0]);
        return 2;
    }
    cublasHandle_t handle, baseline = NULL;
    cudaStream_t stream;
    OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (compare) {
        OK(setenv("NVK_CUBLAS_GEMM_PREFILL_256", "0", 1));
        OK(cublasCreate(&baseline));
        OK(cublasSetStream(baseline, stream));
        OK(setenv("NVK_CUBLAS_GEMM_PREFILL_256", "1", 1));
        printf("mode,");
    }
    OK(cublasCreate(&handle));
    OK(cublasSetStream(handle, stream));
    puts("m,n,k,sample,repeats,us_per_product");
    const int shapes[][2] = {{1024,1024},{1024,2048},{1024,3072},
                             {2048,1024},{3072,1024},{151936,1024}};
    if (!compare) {
        for (size_t i = 0; i < sizeof(shapes)/sizeof(shapes[0]); ++i)
            measure(handle, NULL, stream, shapes[i][0], 1, shapes[i][1]);
    }
    const int lengths[] = {28, 35, 48, 49, 128};
    for (size_t i = 0; i < sizeof(lengths) / sizeof(lengths[0]); ++i)
        for (size_t j = 0; j < 5; ++j)
            measure(handle, baseline, stream, shapes[j][0], lengths[i], shapes[j][1]);
    if (baseline)
        OK(cublasDestroy(baseline));
    OK(cublasDestroy(handle));
    OK(cudaStreamDestroy(stream));
    return 0;
}
