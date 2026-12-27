/* Device-side progress probe for two CUDA streams. Kernels terminate even
 * on a serial driver. Use --serial to verify the negative control. */
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(api) do { CUresult rc_ = (api); if (rc_ != CUDA_SUCCESS) { \
    fprintf(stderr, "%s returned %d\n", #api, rc_); exit(1); } } while (0)

struct Sample {
    uint64_t start, end;
    uint32_t state, saw_peer, sm, last_peer;
};
_Static_assert(sizeof(struct Sample) == 32, "PTX output layout");
enum Mode { Independent, Blocking, Same, Wait, TimedWait, ContextWait, Legacy, LegacyWait, PerThread, Modes };
static const char *const names[] = {
    "nonblocking pair", "blocking pair", "same stream", "event snapshot", "timed event", "context wait",
    "blocking to legacy", "legacy event wait", "per-thread default"
};

/* Two independent writes, followed by a consumer of both, then a copy.
 * Keep reusing the same events and buffers across submission boundaries. */
static void check_visibility(const char *path, CUstream a, CUstream b, CUevent event)
{
    enum { Width = 257, Count = 128 };
    CUmodule mod;
    CUfunction add;
    CUdeviceptr base, one, copy;
    const size_t bytes = Width * sizeof(uint32_t);
    uint32_t host[2 * Width + 2], snapshot[Width];
    CHECK(cuModuleLoad(&mod, path));
    CHECK(cuModuleGetFunction(&add, mod, "vector_add"));
    CHECK(cuMemAlloc(&base, sizeof(host)));
    CHECK(cuMemAlloc(&one, bytes));
    CHECK(cuMemAlloc(&copy, bytes));
    CUdeviceptr x = base + sizeof(uint32_t), y = x + bytes;
    unsigned n = Width;
    void *left[] = {&x, &one, &x, &n};
    void *right[] = {&y, &one, &y, &n};
    void *join[] = {&x, &y, &x, &n};
    CHECK(cuMemsetD32(base, 7, 2 * Width + 2));
    CHECK(cuMemsetD32(one, 1, Width));
    CHECK(cuCtxSynchronize());
    uint32_t expected = 7;
    for (unsigned i = 0; i < Count; ++i) {
        CHECK(cuLaunchKernel(add, 5,1,1, 64,1,1, 0, a, left, NULL));
        CHECK(cuLaunchKernel(add, 5,1,1, 64,1,1, 0, b, right, NULL));
        CHECK(cuEventRecord(event, b));
        CHECK(cuStreamWaitEvent(a, event, 0));
        CHECK(cuLaunchKernel(add, 5,1,1, 64,1,1, 0, a, join, NULL));
        CHECK(cuMemcpyDtoDAsync(copy, x, bytes, a));
        CHECK(cuEventRecord(event, a));
        CHECK(cuStreamWaitEvent(b, event, 0));
        expected += 1 + 8 + i;
    }
    CHECK(cuStreamSynchronize(b));
    CHECK(cuMemcpyDtoH(host, base, sizeof(host)));
    CHECK(cuMemcpyDtoH(snapshot, copy, bytes));
    for (unsigned i = 0; i < Width; ++i) {
        if (host[i+1] != expected || snapshot[i] != expected ||
            host[i+Width+1] != 7 + Count || host[0] != 7 || host[2*Width+1] != 7) {
            fprintf(stderr, "inconsistent join, copy or guard at %u\n", i);
            exit(1);
        }
    }
    CHECK(cuMemFree(copy));
    CHECK(cuMemFree(one));
    CHECK(cuMemFree(base));
    CHECK(cuModuleUnload(mod));
    puts("PASS 128 event-ordered joins, device copies and guards");
}

int main(int argc, char **argv)
{
    int serial = argc == 4 && strcmp(argv[3], "--serial") == 0;
    if (!serial && argc != 3) {
        fprintf(stderr, "usage: %s stream_pair.cubin vector_add.sm_86.cubin [--serial]\n", argv[0]);
        return 2;
    }
    CUcontext context;
    CUstream a, b, blocking, other;
    CUmodule module;
    CUfunction fn;
    CUevent event, timed;
    CUdeviceptr base;
    struct Sample samples[4];
    CHECK(cuInit(0));
    CHECK(cuDevicePrimaryCtxRetain(&context, 0));
    CHECK(cuCtxSetCurrent(context));
    CHECK(cuModuleLoad(&module, argv[1]));
    CHECK(cuModuleGetFunction(&fn, module, "stream_pair"));
    CHECK(cuStreamCreate(&a, CU_STREAM_NON_BLOCKING));
    CHECK(cuStreamCreate(&b, CU_STREAM_NON_BLOCKING));
    CHECK(cuStreamCreate(&blocking, CU_STREAM_DEFAULT));
    CHECK(cuStreamCreate(&other, CU_STREAM_DEFAULT));
    CHECK(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING));
    CHECK(cuEventCreate(&timed, CU_EVENT_DEFAULT));
    CHECK(cuMemAlloc(&base, sizeof(samples)));
    CUdeviceptr x = base + sizeof(*samples), y = x + sizeof(*samples);
    void *left[] = {&x, &y}, *right[] = {&y, &x};
    enum { Trials = 50 };
    int failed = 0;
    for (enum Mode mode = Independent; mode < Modes; mode++) {
        unsigned concurrent = 0;
        int independent = (mode == Independent || mode == Blocking) && !serial;
        for (unsigned t = 0; t < Trials; t++) {
            memset(samples, 0xa5, sizeof(samples));
            memset(samples + 1, 0, sizeof(*samples) * 2);
            CHECK(cuMemcpyHtoD(base, samples, sizeof(samples)));
            CUstream first = (t & 1) ? a : b, second = (t & 1) ? b : a;
            if (mode == Blocking) { first = blocking; second = other; }
            if (mode == LegacyWait) second = blocking;
            if (mode == Same) second = first;
            if (mode == Legacy) { first = blocking; second = CU_STREAM_LEGACY; }
            if (mode == PerThread) { first = CU_STREAM_PER_THREAD; second = first; }
            CHECK(cuLaunchKernel(fn, 1,1,1, 1,1,1, 0, first, left, NULL));
            if (mode == Wait || mode == TimedWait) {
                CUevent e = mode == Wait ? event : timed;
                CHECK(cuEventRecord(e, first));
                CHECK(cuStreamWaitEvent(second, e, 0));
                if (mode == Wait)
                    CHECK(cuEventRecord(e, blocking)); /* cannot change an existing wait */
            } else if (mode == LegacyWait) {
                CHECK(cuEventRecord(event, first));
                CHECK(cuStreamWaitEvent(CU_STREAM_LEGACY, event, 0));
            } else if (mode == ContextWait) {
                CHECK(cuCtxRecordEvent(context, event));
                CHECK(cuCtxWaitEvent(context, event));
            }
            CHECK(cuLaunchKernel(fn, 1,1,1, 1,1,1, 0, second, right, NULL));
            CHECK(cuStreamSynchronize(second));
            CHECK(cuStreamSynchronize(first));
            CHECK(cuMemcpyDtoH(samples, base, sizeof(samples)));
            for (unsigned i = 0; i < sizeof(*samples); ++i)
                if (((unsigned char *)&samples[0])[i] != 0xa5 ||
                    ((unsigned char *)&samples[3])[i] != 0xa5) {
                    fprintf(stderr, "guard corrupted\n");
                    return 1;
                }
            struct Sample u = samples[1], v = samples[2];
            if (u.state != 2 || v.state != 2 || u.end <= u.start || v.end <= v.start)
                return 1;
            int overlap = u.start < v.end && v.start < u.end;
            if (!independent) {
                if (u.end > v.start || u.saw_peer || v.saw_peer ||
                    u.last_peer != 0 || v.last_peer != 2) {
                    fprintf(stderr, "ordering failure: %s trial %u\n", names[mode], t);
                    return 1;
                }
            }
            concurrent += overlap && u.saw_peer && v.saw_peer;
        }
        printf("%s: %u/%d mutual progress and overlapping device times\n",
               names[mode], concurrent, Trials);
        if (independent && concurrent * 100 < Trials * 95)
            failed = 1;
    }
    check_visibility(argv[2], a, b, event);
    CHECK(cuMemFree(base));
    CHECK(cuEventDestroy(timed));
    CHECK(cuEventDestroy(event));
    CHECK(cuStreamDestroy(other));
    CHECK(cuStreamDestroy(blocking));
    CHECK(cuStreamDestroy(b));
    CHECK(cuStreamDestroy(a));
    CHECK(cuModuleUnload(module));
    CHECK(cuCtxSetCurrent(NULL));
    CHECK(cuDevicePrimaryCtxRelease(0));
    return failed;
}
