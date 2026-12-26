#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <time.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { \
    fprintf(stderr, "line %d failed: %s\n", __LINE__, #c); exit(1); \
} } while (0)
#define EXPECT(call, want) do { int rc_ = (int)(call); if (rc_ != (int)(want)) { \
    fprintf(stderr, "line %d: %s returned %d, expected %d\n", __LINE__, #call, rc_, \
            (int)(want)); exit(1); \
} } while (0)
#define DR(call) EXPECT(call, CUDA_SUCCESS)
#define RT(call) EXPECT(call, cudaSuccess)
#define BAD(call) EXPECT(call, CUDA_ERROR_INVALID_VALUE)
static void resolve(const char *name, int version, void *direct, int stream)
{
    void *legacy, *per_thread, *rt;
    CUdriverProcAddressQueryResult status;
    enum cudaDriverEntryPointQueryResult rstatus;
    DR(cuGetProcAddress_v2(name, &legacy, version - 1, 0, &status));
    CHECK(!legacy && status == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    DR(cuGetProcAddress_v2(name, &legacy, version, CU_GET_PROC_ADDRESS_LEGACY_STREAM, &status));
    CHECK(legacy && status == CU_GET_PROC_ADDRESS_SUCCESS);
    DR(cuGetProcAddress_v2(name, &per_thread, 12090, CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &status));
    CHECK(per_thread && (per_thread != legacy) == stream);
    RT(cudaGetDriverEntryPointByVersion(name, &rt, 12090,
         CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &rstatus));
    CHECK(rt == per_thread && rstatus == cudaDriverEntryPointSuccess);
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    CHECK(per_thread == direct);
#else
    CHECK(legacy == direct);
#endif
}

struct Gate {
    CUstream expected;
    atomic_bool started, release, expired;
    atomic_uint calls;
    CUstream received;
    int status;
    uint32_t *readback;
    int correct;
};

enum { N = 257, SIZE = N * sizeof(uint32_t) };

static bool await(const atomic_bool *flag)
{
    const struct timespec delay = {.tv_nsec = 1000000};
    for (int i = 0; i < 5000; ++i) {
        if (atomic_load(flag))
            return true;
        nanosleep(&delay, NULL);
    }
    return false;
}

static void observe(struct Gate *g, CUstream stream, int result)
{
    atomic_fetch_add(&g->calls, 1);
    g->received = stream;
    g->status = result;
    g->correct = 1;
    if (g->readback) {
        for (unsigned i = 0; i < N; ++i)
            if (g->readback[i] != 2*(7 + i*13))
                g->correct = 0;
    }
    atomic_store(&g->started, true);
    if (!await(&g->release))
        atomic_store(&g->expired, true);
}

static void CUDA_CB driver_callback(CUstream stream, CUresult result, void *data)
{
    observe(data, stream, (int)result);
}

static void CUDART_CB runtime_callback(cudaStream_t stream, cudaError_t result, void *data)
{
    observe(data, stream, (int)result);
}

static void verify(const struct Gate *g)
{
    CHECK(atomic_load(&g->calls) == 1 && !atomic_load(&g->expired));
    CHECK(g->received == g->expected && g->status == 0 && g->correct);
}

static CUevent marker(void)
{
    CUevent event;
    DR(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING));
    return event;
}

static void test_order(CUcontext primary, CUfunction add)
{
    CUstream producer, observer;
    DR(cuStreamCreate(&producer,CU_STREAM_NON_BLOCKING));
    DR(cuStreamCreate(&observer,CU_STREAM_NON_BLOCKING));
    CUevent before = marker(), snapshot = marker(), after = marker(), stop, start;
    DR(cuEventCreate(&start,CU_EVENT_DEFAULT));
    DR(cuEventCreate(&stop,CU_EVENT_DEFAULT));
    CUdeviceptr x, y;
    DR(cuMemAlloc(&x, SIZE));
    DR(cuMemAlloc(&y, SIZE));
    uint32_t *p;
    RT(cudaMallocHost((void **)&p,SIZE));
    for (unsigned i = 0; i < N; ++i)
        p[i] = i*13 + 7;
    DR(cuCtxRecordEvent(primary,start));
    DR(cuMemcpyHtoDAsync(x,p,SIZE,producer));
    unsigned n = N;
    void *args[] = {&x,&x,&y,&n};
    DR(cuLaunchKernel(add,5,1,1,64,1,1,0,producer,args,NULL));
    DR(cuMemcpyDtoHAsync(p,y,SIZE,producer));
    DR(cuCtxRecordEvent(primary,before));
    struct Gate first = {.expected=producer, .readback=p};
    struct Gate second = {.expected=observer};
    DR(cuStreamAddCallback(producer,driver_callback,&first,0));
    CHECK(await(&first.started));
    DR(cuEventQuery(before));
    DR(cuStreamDestroy(producer));
    DR(cuCtxRecordEvent(primary,snapshot));
    EXPECT(cuEventQuery(snapshot),CUDA_ERROR_NOT_READY);
    DR(cuCtxWaitEvent(primary,snapshot));
    DR(cuEventRecord(after,observer));
    EXPECT(cuEventQuery(after),CUDA_ERROR_NOT_READY);
    RT(cudaStreamAddCallback(observer,runtime_callback,&second,0));
    DR(cuCtxRecordEvent(primary,stop));
    CHECK(!atomic_load(&first.expired) && !atomic_load(&second.started));
    atomic_store(&first.release,true);
    CHECK(await(&second.started));
    DR(cuEventQuery(snapshot));
    DR(cuEventQuery(after));
    EXPECT(cuEventQuery(stop),CUDA_ERROR_NOT_READY);
    DR(cuCtxRecordEvent(primary,snapshot));
    EXPECT(cuEventQuery(snapshot),CUDA_ERROR_NOT_READY);
    DR(cuEventQuery(after));
    atomic_store(&second.release,true);
    DR(cuEventSynchronize(stop));
    DR(cuEventSynchronize(snapshot));
    verify(&first);
    verify(&second);
    float ms = -1;
    DR(cuEventElapsedTime(&ms,start,stop));
    CHECK(ms >= 0);
    DR(cuEventDestroy(stop));
    DR(cuEventDestroy(start));
    DR(cuEventDestroy(snapshot));
    DR(cuEventDestroy(before));
    DR(cuEventDestroy(after));
    DR(cuStreamDestroy(observer));
    RT(cudaFreeHost(p));
    DR(cuMemFree(y));
    DR(cuMemFree(x));
    puts("PASS GPU vector_add, 257 exact pinned values, callback order, retired stream and timed snapshots");
}

static void test_cross_context(CUcontext primary, CUcontext other)
{
    CUevent source = marker(), unused = marker();
    CUstream producer;
    DR(cuStreamCreate(&producer,CU_STREAM_NON_BLOCKING));
    DR(cuCtxSetCurrent(other));
    CUevent independent = marker(), inherited = marker(), late = marker();
    CUstream s;
    DR(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING));
    DR(cuCtxSetCurrent(primary));
    struct Gate first = {.expected=producer}, second = {.expected=producer};
    DR(cuStreamAddCallback(producer,driver_callback,&first,0));
    CHECK(await(&first.started));
    DR(cuCtxRecordEvent(primary,source));
    EXPECT(cuCtxRecordEvent(other,source),CUDA_ERROR_INVALID_HANDLE);
    DR(cuCtxWaitEvent(other,unused));
    DR(cuCtxRecordEvent(other,independent));
    DR(cuCtxSetCurrent(other));
    DR(cuCtxSynchronize());
    CHECK(!atomic_load(&first.expired));
    DR(cuCtxSetCurrent(NULL));
    DR(cuCtxWaitEvent(other,source));
    DR(cuCtxRecordEvent(other,inherited));
    CUcontext current;
    DR(cuCtxGetCurrent(&current));
    CHECK(!current);
    DR(cuCtxSetCurrent(other));
    DR(cuEventQuery(independent));
    EXPECT(cuEventQuery(inherited),CUDA_ERROR_NOT_READY);
    DR(cuEventRecord(late,s));
    EXPECT(cuEventQuery(late),CUDA_ERROR_NOT_READY);
    CUevent ptds = marker(), legacy = marker(), fresh = marker();
    DR(cuEventRecord(ptds,CU_STREAM_PER_THREAD));
    DR(cuEventRecord(legacy,CU_STREAM_LEGACY));
    CUstream t;
    DR(cuStreamCreate(&t,CU_STREAM_NON_BLOCKING));
    DR(cuEventRecord(fresh,t));
    EXPECT(cuEventQuery(ptds),CUDA_ERROR_NOT_READY);
    EXPECT(cuEventQuery(legacy),CUDA_ERROR_NOT_READY);
    EXPECT(cuEventQuery(fresh),CUDA_ERROR_NOT_READY);
    DR(cuCtxSetCurrent(primary));
    RT(cudaStreamAddCallback(producer,runtime_callback,&second,0));
    DR(cuCtxRecordEvent(primary,source));
    DR(cuEventDestroy(source));
    EXPECT(cuCtxWaitEvent(other,source),CUDA_ERROR_INVALID_HANDLE);
    EXPECT(cuCtxRecordEvent(primary,source),CUDA_ERROR_INVALID_HANDLE);
    CHECK(!atomic_load(&first.expired));
    atomic_store(&first.release,true);
    CHECK(await(&second.started));
    DR(cuCtxSetCurrent(other));
    DR(cuEventQuery(inherited));
    DR(cuEventQuery(late));
    DR(cuEventQuery(ptds));
    DR(cuEventQuery(legacy));
    DR(cuEventQuery(fresh));
    atomic_store(&second.release,true);
    DR(cuStreamDestroy(s));
    DR(cuStreamDestroy(t));
    DR(cuEventDestroy(independent));
    DR(cuEventDestroy(inherited));
    DR(cuEventDestroy(late));
    DR(cuEventDestroy(ptds));
    DR(cuEventDestroy(legacy));
    DR(cuEventDestroy(fresh));
    DR(cuCtxSetCurrent(primary));
    DR(cuStreamSynchronize(producer));
    verify(&first);
    verify(&second);
    DR(cuStreamDestroy(producer));
    DR(cuEventDestroy(unused));
    puts("PASS context isolation, foreign wait snapshot, new and existing streams, re-record and destruction");
}

struct ThreadArgs {
    CUcontext context;
    struct Gate gate;
};

static void *thread_callback(void *opaque)
{
    struct ThreadArgs *args = opaque;
    DR(cuCtxSetCurrent(args->context));
    DR(cuStreamAddCallback(CU_STREAM_PER_THREAD,driver_callback,&args->gate,0));
    DR(cuCtxSetCurrent(NULL));
    return NULL;
}

static void test_threads(CUcontext context)
{
    struct ThreadArgs args = {.context=context, .gate={.expected=CU_STREAM_PER_THREAD}};
    pthread_t worker;
    CHECK(!pthread_create(&worker,NULL,thread_callback,&args));
    CHECK(!pthread_join(worker,NULL));
    CHECK(await(&args.gate.started));
    CUevent e = marker();
    DR(cuCtxRecordEvent(context,e));
    EXPECT(cuEventQuery(e),CUDA_ERROR_NOT_READY);
    atomic_store(&args.gate.release,true);
    DR(cuEventSynchronize(e));
    verify(&args.gate);
    DR(cuEventDestroy(e));
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    CUstream expected = CU_STREAM_PER_THREAD;
#else
    CUstream expected = NULL;
#endif
    struct Gate driver = {.expected=expected, .release=true};
    struct Gate runtime = {.expected=expected, .release=true};
    DR(cuStreamAddCallback(NULL,driver_callback,&driver,0));
    RT(cudaStreamAddCallback(NULL,runtime_callback,&runtime,0));
    DR(cuStreamSynchronize(NULL));
    verify(&driver);
    verify(&runtime);
    puts("PASS exited submitting thread, per-thread stream and both default callback APIs");
}

static void invalidated(CUstream s)
{
    CUgraph g = NULL;
    EXPECT(cuStreamEndCapture(s,&g),CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
    CHECK(!g);
}

static void test_capture(CUcontext primary, CUcontext other)
{
    CUstream s,t;
    CUevent e = marker();
    DR(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING));
    DR(cuStreamCreate(&t,CU_STREAM_NON_BLOCKING));
    DR(cuStreamBeginCapture(s,CU_STREAM_CAPTURE_MODE_RELAXED));
    DR(cuStreamBeginCapture(t,CU_STREAM_CAPTURE_MODE_RELAXED));
    EXPECT(cuCtxRecordEvent(primary,e),CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    invalidated(t);
    invalidated(s);
    DR(cuStreamBeginCapture(s,CU_STREAM_CAPTURE_MODE_RELAXED));
    EXPECT(cuCtxWaitEvent(primary,e),CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    invalidated(s);
    DR(cuStreamBeginCapture(s,CU_STREAM_CAPTURE_MODE_RELAXED));
    DR(cuEventRecord(e,s));
    EXPECT(cuCtxWaitEvent(other,e),CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    invalidated(s);
    struct Gate never = {.release=true};
    DR(cuStreamBeginCapture(s,CU_STREAM_CAPTURE_MODE_GLOBAL));
    EXPECT(cuStreamAddCallback(s,driver_callback,&never,0),CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    invalidated(s);
    DR(cuStreamBeginCapture(s,CU_STREAM_CAPTURE_MODE_GLOBAL));
    EXPECT(cudaStreamAddCallback(s,runtime_callback,&never,0),cudaErrorStreamCaptureUnsupported);
    EXPECT(cudaGetLastError(),cudaErrorStreamCaptureUnsupported);
    invalidated(s);
    BAD(cuStreamAddCallback(s,NULL,&never,0));
    BAD(cuStreamAddCallback(s,driver_callback,&never,1));
    EXPECT(cudaStreamAddCallback(s,NULL,&never,0),cudaErrorInvalidValue);
    EXPECT(cudaGetLastError(),cudaErrorInvalidValue);
    EXPECT(cudaStreamAddCallback(s,runtime_callback,&never,1),cudaErrorInvalidValue);
    EXPECT(cudaGetLastError(),cudaErrorInvalidValue);
    DR(cuStreamDestroy(t));
    EXPECT(cuStreamAddCallback(t,driver_callback,&never,0),CUDA_ERROR_INVALID_HANDLE);
    EXPECT(cuCtxWaitEvent(NULL,e),CUDA_ERROR_INVALID_CONTEXT);
    EXPECT(cuCtxRecordEvent(primary,NULL),CUDA_ERROR_INVALID_HANDLE);
    DR(cuStreamDestroy(s));
    DR(cuEventDestroy(e));
    DR(cuCtxSynchronize());
    CHECK(!atomic_load(&never.calls));
    puts("PASS concurrent capture invalidation, captured foreign event, callback rejection and stale handles");
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    DR(cuInit(0));
    CUcontext primary, other, popped;
    DR(cuDevicePrimaryCtxRetain(&primary,0));
    DR(cuCtxSetCurrent(primary));
    DR(cuCtxCreate_v2(&other,0,0));
    DR(cuCtxPopCurrent(&popped));
    CHECK(popped == other);
    resolve("cuCtxRecordEvent",12050,(void *)cuCtxRecordEvent,0);
    resolve("cuCtxWaitEvent",12050,(void *)cuCtxWaitEvent,0);
    resolve("cuStreamAddCallback",5000,(void *)cuStreamAddCallback,1);
    CUmodule module;
    CUfunction add;
    DR(cuModuleLoad(&module,argv[1]));
    DR(cuModuleGetFunction(&add,module,"vector_add"));
    test_order(primary,add);
    test_cross_context(primary,other);
    test_threads(primary);
    test_capture(primary,other);
    DR(cuCtxDestroy(other));
    EXPECT(cuCtxWaitEvent(other,NULL),CUDA_ERROR_INVALID_CONTEXT);
    DR(cuModuleUnload(module));
    DR(cuCtxSetCurrent(NULL));
    DR(cuDevicePrimaryCtxRelease(0));
    return 0;
}
