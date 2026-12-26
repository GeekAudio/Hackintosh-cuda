/* Compare ordinary and uploaded graph replay on the same CUDA stream.
 * Times include queue backpressure. Synchronization is timed separately. */
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define DR(call) do { CUresult result_ = (call); if (result_ != CUDA_SUCCESS) { \
    fprintf(stderr, "%s returned %d\n", #call, (int)result_); exit(1); \
} } while (0)

enum { N = 257, Words = N + 2, Bytes = Words * sizeof(uint32_t), Pairs = 10 };

static uint64_t now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0)
        exit(1);
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static int measure(CUfunction function, CUstream stream, CUdeviceptr base,
                   CUdeviceptr increment, unsigned kernels)
{
    const unsigned launches = 4096 / kernels;
    unsigned count = N;
    CUdeviceptr x = base + sizeof(uint32_t);
    void *args[] = {&x, &increment, &x, &count};
    CUgraph graph;
    CUgraphExec exec[2];
    DR(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    for (unsigned i = 0; i < kernels; ++i)
        DR(cuLaunchKernel(function, 5,1,1, 64,1,1, 0, stream, args, NULL));
    DR(cuStreamEndCapture(stream, &graph));
    DR(cuGraphInstantiateWithFlags(&exec[0], graph, 0));
    DR(cuGraphInstantiateWithFlags(&exec[1], graph, 0));
    DR(cuGraphUpload(exec[1], stream));
    DR(cuStreamSynchronize(stream));
    DR(cuGraphDestroy(graph));

    /* Discard the first pair and alternate the order thereafter. */
    for (int pair = -1; pair < Pairs; ++pair) {
        for (int order = 0; order < 2; ++order) {
            int uploaded = (pair + order + 2) % 2;
            DR(cuMemsetD32(base, 7, Words));
            DR(cuStreamSynchronize(stream));
            uint64_t start = now();
            for (unsigned i = 0; i < launches; ++i)
                DR(cuGraphLaunch(exec[uploaded], stream));
            uint64_t submitted = now();
            DR(cuStreamSynchronize(stream));
            uint64_t finished = now();
            uint32_t out[Words];
            DR(cuMemcpyDtoH(out, base, Bytes));
            for (unsigned i = 0; i < Words; ++i) {
                uint32_t expected = (i && i <= N) ? 7 + kernels * launches : 7;
                if (out[i] != expected) {
                    fprintf(stderr, "word %u: expected %u, got %u\n", i, expected, out[i]);
                    return 1;
                }
            }
            if (pair >= 0)
                printf("%u,%u,%d,%d,%.6f,%.6f\n", kernels, launches, pair, uploaded,
                       (submitted - start) / (1000.0 * launches),
                       (finished - start) / (1000.0 * launches));
        }
    }
    DR(cuGraphExecDestroy(exec[0]));
    DR(cuGraphExecDestroy(exec[1]));
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s vector_add.sm_86.cubin\n", argv[0]);
        return 2;
    }
    CUcontext context;
    CUmodule module;
    CUfunction function;
    CUstream stream;
    CUdeviceptr base, increment;
    DR(cuInit(0));
    DR(cuDevicePrimaryCtxRetain(&context, 0));
    DR(cuCtxSetCurrent(context));
    DR(cuModuleLoad(&module, argv[1]));
    DR(cuModuleGetFunction(&function, module, "vector_add"));
    DR(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    DR(cuMemAlloc(&base, Bytes));
    DR(cuMemAlloc(&increment, N * sizeof(uint32_t)));
    DR(cuMemsetD32(increment, 1, N));
    puts("kernels,launches,pair,uploaded,submit_us_per_graph,total_us_per_graph");
    for (unsigned n = 1; n <= 64; n *= 4)
        if (measure(function, stream, base, increment, n))
            return 1;
    DR(cuMemFree(increment));
    DR(cuMemFree(base));
    DR(cuStreamDestroy(stream));
    DR(cuModuleUnload(module));
    DR(cuCtxSetCurrent(NULL));
    DR(cuDevicePrimaryCtxRelease(0));
    return 0;
}
