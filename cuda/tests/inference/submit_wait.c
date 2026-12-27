/* Compare the host cost of dependent launches with different sync intervals.
 * The calibrated GPU pass is separate: timestamp queries change the workload.
 * Build against the same unpacked SDK as the model under test. */
#include <cuda.h>
#include "kernel_trace_record.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(call) do { CUresult rc = (call); if (rc != CUDA_SUCCESS) { \
    fprintf(stderr, "%s returned %d\n", #call, rc); exit(1); } } while (0)

enum { Width = 257, Steps = 256, Pairs = 10 };

static uint64_t now(void)
{
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value))
        exit(1);
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) + value.tv_nsec;
}

static uint64_t gpu_time(CUcontext context, unsigned long long stream_id, uint64_t before)
{
    uint64_t total = 0, dropped = 0;
    unsigned seen = 0;
    for (;;) {
        struct CudaVkKernelTraceRecord r = {0};
        int available = 0;
        CHECK(nvkCudaTracePop(context, &r, &available));
        if (!available)
            break;
        if (!r.name || strcmp(r.name, "vector_add") || r.stream_id != stream_id ||
            r.context_id != (uintptr_t)context || r.end_ns < r.start_ns ||
            r.api_end_ns < r.api_start_ns || r.api_start_ns == 0) {
            fprintf(stderr, "unexpected trace metadata\n");
            exit(1);
        }
        total += r.end_ns - r.start_ns;
        ++seen;
        nvkCudaTraceRecordRelease(&r);
    }
    CHECK(nvkCudaTraceDropped(context, &dropped));
    dropped -= before;
    if (seen < Steps && seen + dropped == Steps) {
        fprintf(stderr, "discard incomplete trace: %u of %d records\n", seen, Steps);
        return 0;
    }
    if (seen != Steps || dropped != 0 || !total) {
        fprintf(stderr, "invalid GPU sample: %u records, %" PRIu64 " dropped\n", seen, dropped);
        exit(1);
    }
    return total;
}

int main(int argc, char **argv)
{
    if (argc != 2 || getenv("NVK_CUDA_KERNEL_PROFILE") || getenv("NVK_CUDA_TRACE_LAUNCH")) {
        fprintf(stderr, "pass vector_add.sm_86.cubin and disable external kernel tracing\n");
        return 2;
    }
    CUcontext context;
    CUmodule module;
    CUfunction add;
    CUstream stream;
    unsigned long long stream_id;
    CUdeviceptr base, one;
    uint32_t out[Width + 2];
    CHECK(cuInit(0));
    CHECK(cuDevicePrimaryCtxRetain(&context, 0));
    CHECK(cuCtxSetCurrent(context));
    CHECK(cuModuleLoad(&module, argv[1]));
    CHECK(cuModuleGetFunction(&add, module, "vector_add"));
    CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    CHECK(cuStreamGetId(stream, &stream_id));
    CHECK(cuMemAlloc(&base, sizeof(out)));
    CHECK(cuMemAlloc(&one, Width * sizeof(*out)));
    CHECK(cuMemsetD32(one, 1, Width));
    CUdeviceptr data = base + sizeof(*out);
    unsigned n = Width;
    void *args[] = {&data, &one, &data, &n};
    const unsigned intervals[] = {1, 16, 64, Steps};
    puts("pair,interval,traced,submit_us,wait_us,total_us,gpu_us");
    for (int pair = -1; pair < Pairs; ++pair) {
        for (int i = 0; i < 4; ++i) {
            unsigned interval = intervals[(pair & 1) ? 3 - i : i];
            unsigned retries = 0;
            for (int order = 0; order < 2; ++order) {
                int traced = (pair + order + 2) % 2;
                CHECK(cuMemsetD32(base, 7, Width + 2));
                CHECK(cuCtxSynchronize());
                uint64_t before = 0;
                if (traced) {
                    CHECK(nvkCudaTraceDropped(context, &before));
                    CHECK(nvkCudaTraceEnable(context));
                }
                uint64_t submit = 0, wait = 0;
                for (unsigned j = 0; j < Steps; j += interval) {
                    uint64_t start = now();
                    for (unsigned k = 0; k < interval; ++k)
                        CHECK(cuLaunchKernel(add, 5, 1, 1, 64, 1, 1, 0, stream, args, NULL));
                    uint64_t queued = now();
                    CHECK(cuStreamSynchronize(stream));
                    submit += queued - start;
                    wait += now() - queued;
                }
                uint64_t gpu = 0;
                if (traced) {
                    gpu = gpu_time(context, stream_id, before);
                    CHECK(nvkCudaTraceDisable(context));
                }
                CHECK(cuMemcpyDtoH(out, base, sizeof(out)));
                for (unsigned j = 0; j < Width + 2; ++j) {
                    if (out[j] != (j && j <= Width ? 7 + Steps : 7)) {
                        fprintf(stderr, "incorrect data or guard at index %u\n", j);
                        return 1;
                    }
                }
                if (traced && !gpu) {
                    if (++retries > 4)
                        return 1;
                    --order;
                    continue;
                }
                if (pair >= 0) {
                    const double scale = 1.0 / (Steps * 1000.0);
                    printf("%d,%u,%d,%.6f,%.6f,%.6f,", pair, interval, traced,
                           submit * scale, wait * scale, (submit + wait) * scale);
                    if (traced)
                        printf("%.6f", gpu * scale);
                    putchar('\n');
                }
            }
        }
    }
    CHECK(cuMemFree(one));
    CHECK(cuMemFree(base));
    CHECK(cuStreamDestroy(stream));
    CHECK(cuModuleUnload(module));
    CHECK(cuCtxSetCurrent(NULL));
    CHECK(cuDevicePrimaryCtxRelease(0));
    return 0;
}
