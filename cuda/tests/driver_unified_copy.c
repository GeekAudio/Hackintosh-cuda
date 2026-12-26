#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PTR(p) ((CUdeviceptr)(uintptr_t)(p))
#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "unified copy line %d failed: %s\n", __LINE__, #x); exit(1); \
} } while (0)
#define EXPECT(call, expected) do { \
    CUresult rc_ = (call); \
    if (rc_ != (expected)) { \
        fprintf(stderr, "%s returned %d, expected %d at line %d\n", \
                #call, (int)rc_, (int)(expected), __LINE__); exit(1); \
    } \
} while (0)
#define OK(call) EXPECT(call, CUDA_SUCCESS)
#define INVALID(call) EXPECT(call, CUDA_ERROR_INVALID_VALUE)

static void resolve(const char *name, void *direct)
{
    void *old, *legacy, *ptds, *runtime;
    CUdriverProcAddressQueryResult status;
    enum cudaDriverEntryPointQueryResult rt;
    const unsigned int per_thread = CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM;
    OK(cuGetProcAddress_v2(name, &old, 3999, per_thread, &status));
    CHECK(!old && status == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    OK(cuGetProcAddress_v2(name, &legacy, 4000, CU_GET_PROC_ADDRESS_LEGACY_STREAM, &status));
    CHECK(legacy && status == CU_GET_PROC_ADDRESS_SUCCESS);
    OK(cuGetProcAddress_v2(name, &old, 6999, per_thread, &status));
    CHECK(old == legacy);
    OK(cuGetProcAddress_v2(name, &ptds, 7000, per_thread, &status));
    CHECK(ptds && legacy != ptds && status == CU_GET_PROC_ADDRESS_SUCCESS);
    CHECK(cudaGetDriverEntryPointByVersion(name, &runtime, 12090, per_thread, &rt) ==
          cudaSuccess && rt == cudaDriverEntryPointSuccess && runtime == ptds);
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    CHECK(direct == ptds);
#else
    CHECK(direct == legacy);
#endif
}

static void linear(void)
{
    enum { N = 259 };
    unsigned char input[N], result[N + 2], host[N];
    for (int i = 0; i < N; ++i)
        input[i] = (unsigned char)(i * 19 + 7);
    CUdeviceptr a, b;
    OK(cuMemAlloc(&a, N + 2));
    OK(cuMemAlloc(&b, N + 2));
    OK(cuMemsetD8(b, 0xa5, N + 2));
    OK(cuMemcpy(0, 0, 0));
    OK(cuMemcpyAsync(0, 0, 0, NULL));
    OK(cuMemcpy(PTR(host), PTR(input), N));
    CHECK(memcmp(input, host, N) == 0);
    OK(cuMemcpy(a + 1, PTR(host), N));
    OK(cuMemcpy(b + 1, a + 1, N));
    OK(cuMemcpy(PTR(result), b, sizeof(result)));
    CHECK(result[0] == 0xa5 && result[N + 1] == 0xa5 && !memcmp(result + 1, input, N));
    memset(host, 0, N);
    OK(cuMemcpyAsync(PTR(host), PTR(input), N, NULL));
    OK(cuMemcpyAsync(a + 1, PTR(host), N, NULL));
    OK(cuMemcpyAsync(b + 1, a + 1, N, NULL));
    memset(result, 0, sizeof(result));
    OK(cuMemcpyAsync(PTR(result), b, sizeof(result), NULL));
    OK(cuCtxSynchronize());
    CHECK(result[0] == 0xa5 && result[N + 1] == 0xa5 && !memcmp(result + 1, input, N));
    INVALID(cuMemcpy(b, 0, 1));
    INVALID(cuMemcpy(b, UINT64_MAX - 1, 8));
    INVALID(cuMemcpy(b + 2, PTR(input), N + 1));
    INVALID(cuMemcpyAsync(b, a + 2, N + 1, NULL));
    INVALID(cuMemcpyAsync(a + 1, a, N, NULL));
    INVALID(cuMemcpy(PTR(input + 1), PTR(input), N - 1));
    unsigned char readback[N + 2];
    OK(cuMemcpy(PTR(readback), b, sizeof(readback)));
    CHECK(!memcmp(result, readback, sizeof(result)));
    CUdeviceptr alias;
    void *pinned;
    OK(cuMemAllocHost(&pinned, N + 2));
    OK(cuMemHostGetDevicePointer(&alias, pinned, 0));
    OK(cuMemcpy(alias, PTR(result), sizeof(result)));
    CHECK(!memcmp(result, pinned, sizeof(result)));
    INVALID(cuMemcpy(PTR(pinned) + 1, alias, N));
    INVALID(cuMemcpyAsync(alias + 1, PTR(pinned), N, NULL));
    CHECK(!memcmp(result, pinned, sizeof(result)));
    OK(cuMemFreeHost(pinned));
    OK(cuMemFree(b));
    OK(cuMemFree(a));
    puts("PASS automatic HtoH/HtoD/DtoD/DtoH, odd byte counts, alias overlap and bounds");
}

static void rectangles(CUstream stream)
{
    enum { P = 29, H = 5, D = 3, N = P * H * D };
    unsigned char input[N], result[N], expected[N];
    for (int i = 0; i < N; ++i)
        input[i] = (unsigned char)(i * 43 + 11);
    memset(expected, 0xab, N);
    CUdeviceptr p;
    OK(cuMemAlloc(&p, N));
    OK(cuMemsetD8(p, 0xab, N));
    CUDA_MEMCPY2D rect = {
        .srcMemoryType = CU_MEMORYTYPE_UNIFIED, .srcDevice = PTR(input),
        .srcXInBytes = 5, .srcY = 2, .srcPitch = P,
        .dstMemoryType = CU_MEMORYTYPE_UNIFIED, .dstDevice = p,
        .dstXInBytes = 3, .dstY = 1, .dstPitch = P, .WidthInBytes = 13, .Height = 3
    };
    OK(cuMemcpy2DUnaligned(&rect));
    CHECK(rect.srcMemoryType == CU_MEMORYTYPE_UNIFIED && rect.srcDevice == PTR(input));
    for (int y = 0; y < 3; ++y)
        memcpy(expected + (1 + y) * P + 3, input + (2 + y) * P + 5, 13);
    OK(cuMemcpy(PTR(result), p, N));
    CHECK(!memcmp(result, expected, N));
    CUDA_MEMCPY3D vol = {
        .srcMemoryType = CU_MEMORYTYPE_UNIFIED, .srcDevice = PTR(input),
        .srcPitch = P, .srcHeight = H, .srcXInBytes = 4, .srcY = 1,
        .dstMemoryType = CU_MEMORYTYPE_DEVICE, .dstDevice = p,
        .dstPitch = P, .dstHeight = H, .dstXInBytes = 1, .dstY = 2, .dstZ = 1,
        .WidthInBytes = 17, .Height = 3, .Depth = 2
    };
    OK(cuMemcpy3DAsync(&vol, stream));
    OK(cuStreamSynchronize(stream));
    for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 3; ++y)
            memcpy(expected + ((z + 1) * H + y + 2) * P + 1,
                   input + (z * H + y + 1) * P + 4, 17);
    vol.dstDevice = p + 12;
    vol.dstMemoryType = CU_MEMORYTYPE_UNIFIED;
    INVALID(cuMemcpy3D(&vol));
    rect.srcDevice = p;
    rect.dstDevice = PTR(result);
    rect.srcXInBytes = rect.dstXInBytes = rect.srcY = rect.dstY = 0;
    rect.WidthInBytes = P;
    rect.Height = H * D;
    memset(result, 0, N);
    OK(cuMemcpy2DAsync(&rect, stream));
    OK(cuStreamSynchronize(stream));
    CHECK(!memcmp(result, expected, N));
    OK(cuMemFree(p));
    puts("PASS unified 2D and mixed 3D pitches, offsets, untouched padding and rejected last row");
}

static void registered(CUstream producer, CUstream consumer)
{
    unsigned char input[513], output[513], expected[513];
    for (size_t i = 0; i < sizeof(input); ++i)
        expected[i] = input[i] = (unsigned char)(31 * i + 127);
    memset(output, 0, sizeof(output));
    CUdeviceptr gpu;
    CUevent copied;
    OK(cuMemAlloc(&gpu, sizeof(input)));
    OK(cuEventCreate(&copied, CU_EVENT_DISABLE_TIMING));
    OK(cuMemHostRegister(input, sizeof(input), CU_MEMHOSTREGISTER_READ_ONLY));
    OK(cuMemcpyAsync(gpu, PTR(input), sizeof(input), producer));
    OK(cuEventRecord(copied, producer));
    OK(cuStreamWaitEvent(consumer, copied, 0));
    OK(cuMemcpyAsync(PTR(output), gpu, sizeof(output), consumer));
    OK(cuStreamSynchronize(consumer));
    CHECK(!memcmp(output, expected, sizeof(expected)));
    OK(cuMemsetD8(gpu, 0x35, sizeof(input)));
    INVALID(cuMemcpy(PTR(input), gpu, sizeof(input)));
    INVALID(cuMemcpyAsync(PTR(input + 1), gpu, sizeof(input) - 1, consumer));
    CHECK(!memcmp(input, expected, sizeof(input)));
    OK(cuMemHostUnregister(input));
    OK(cuEventDestroy(copied));
    OK(cuMemFree(gpu));
    puts("PASS registered read-only source, event-ordered pageable readback, rejected writes");
}

static void graph(CUcontext context, CUstream producer, CUstream consumer, CUfunction add)
{
    unsigned int n = 257;
    size_t bytes = n * sizeof(uint32_t);
    uint32_t *a, *b, *out;
    CUdeviceptr x, y, z, scratch;
    OK(cuMemAllocHost((void **)&a, bytes));
    OK(cuMemAllocHost((void **)&b, bytes));
    OK(cuMemAllocHost((void **)&out, bytes + 8));
    OK(cuMemAlloc(&x, bytes));
    OK(cuMemAlloc(&y, bytes));
    OK(cuMemAlloc(&z, bytes));
    OK(cuMemAlloc(&scratch, bytes));
    CUevent ready;
    OK(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING));
    CUgraph graph;
    CUgraphExec exec;
    OK(cuStreamBeginCapture(producer, CU_STREAM_CAPTURE_MODE_GLOBAL));
    OK(cuMemcpyAsync(x, PTR(a), bytes, producer));
    OK(cuMemcpyAsync(y, PTR(b), bytes, producer));
    void *args[] = {&x, &y, &z, &n};
    OK(cuLaunchKernel(add, 5, 1, 1, 64, 1, 1, 0, producer, args, NULL));
    OK(cuMemcpyAsync(scratch, z, bytes, producer));
    OK(cuMemcpyAsync(PTR(out + 1), scratch, bytes, producer));
    OK(cuStreamEndCapture(producer, &graph));
    size_t count = 0;
    OK(cuGraphGetNodes(graph, NULL, &count));
    CHECK(count == 5);
    OK(cuGraphInstantiateWithFlags(&exec, graph, 0));
    OK(cuGraphDestroy(graph));
    for (unsigned int run = 0; run < 3; ++run) {
        for (unsigned int i = 0; i < n; ++i) {
            a[i] = i * 17 + run;
            b[i] = 9 + i * 11 + run * 31;
        }
        memset(out, 0xa5, bytes + 8);
        OK(cuGraphLaunch(exec, producer));
        OK(cuEventRecord(ready, producer));
        OK(cuStreamWaitEvent(consumer, ready, 0));
        OK(cuStreamSynchronize(consumer));
        CHECK(out[0] == 0xa5a5a5a5u && out[n + 1] == out[0]);
        for (unsigned int i = 0; i < n; ++i)
            CHECK(out[i + 1] == a[i] + b[i]);
    }
    OK(cuGraphExecDestroy(exec));
    puts("PASS five-node CUDA Graph, 3 changing inputs, cross-stream event and 771 guarded GPU sums");

    CUgraphNode node;
    CUDA_MEMCPY3D request = {
        .srcMemoryType = CU_MEMORYTYPE_UNIFIED, .srcDevice = PTR(a), .srcPitch = bytes,
        .dstMemoryType = CU_MEMORYTYPE_UNIFIED, .dstDevice = x, .dstPitch = bytes,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    OK(cuGraphCreate(&graph, 0));
    OK(cuGraphAddMemcpyNode(&node, graph, NULL, 0, &request, context));
    CUDA_MEMCPY3D got;
    OK(cuGraphMemcpyNodeGetParams(node, &got));
    CHECK(got.srcMemoryType == CU_MEMORYTYPE_HOST && got.srcHost == a &&
          got.dstMemoryType == CU_MEMORYTYPE_DEVICE && got.dstDevice == x);
    CHECK(request.srcMemoryType == CU_MEMORYTYPE_UNIFIED);
    OK(cuGraphInstantiateWithFlags(&exec, graph, 0));
    request.srcDevice = PTR(b);
    OK(cuGraphExecMemcpyNodeSetParams(exec, node, &request, context));
    request.srcDevice = y;
    INVALID(cuGraphExecMemcpyNodeSetParams(exec, node, &request, context));
    OK(cuMemsetD8(x, 0, bytes));
    OK(cuGraphLaunch(exec, producer));
    OK(cuMemcpyAsync(PTR(out), x, bytes, producer));
    OK(cuStreamSynchronize(producer));
    CHECK(!memcmp(out, b, bytes));
    OK(cuGraphExecDestroy(exec));
    OK(cuGraphDestroy(graph));
    /* Both host endpoints are pinned. Verify that the host copy is
     * captured, stays ordered with the upload and re-reads a changed input. */
    OK(cuStreamBeginCapture(producer, CU_STREAM_CAPTURE_MODE_GLOBAL));
    OK(cuMemcpyAsync(PTR(b), PTR(a), bytes, producer));
    OK(cuMemcpyAsync(x, PTR(b), bytes, producer));
    OK(cuMemcpyAsync(PTR(out), x, bytes, producer));
    OK(cuStreamEndCapture(producer, &graph));
    OK(cuGraphGetNodes(graph, NULL, &count));
    CHECK(count == 3);
    OK(cuGraphInstantiateWithFlags(&exec, graph, 0));
    OK(cuGraphDestroy(graph));
    for (int i = 0; i < 2; ++i) {
        memset(a, 17 + i, bytes);
        memset(b, 0, bytes);
        memset(out, 0x55, bytes);
        OK(cuGraphLaunch(exec, producer));
        OK(cuStreamSynchronize(producer));
        CHECK(!memcmp(a, b, bytes) && !memcmp(a, out, bytes));
    }
    OK(cuGraphExecDestroy(exec));
    puts("PASS pinned HtoH capture ordered before HtoD and DtoH across two replays");
    OK(cuEventDestroy(ready));
    OK(cuMemFree(scratch));
    OK(cuMemFree(z));
    OK(cuMemFree(y));
    OK(cuMemFree(x));
    OK(cuMemFreeHost(out));
    OK(cuMemFreeHost(b));
    OK(cuMemFreeHost(a));
    puts("PASS explicit unified copy node, executable update and rejected change of direction");
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    OK(cuInit(0));
    CUcontext context;
    OK(cuDevicePrimaryCtxRetain(&context, 0));
    OK(cuCtxSetCurrent(context));
    resolve("cuMemcpy", (void *)cuMemcpy);
    resolve("cuMemcpyAsync", (void *)cuMemcpyAsync);
    int uva = -1, runtime = -1;
    OK(cuDeviceGetAttribute(&uva, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, 0));
    CHECK(cudaDeviceGetAttribute(&runtime, cudaDevAttrUnifiedAddressing, 0) == cudaSuccess);
    CHECK(uva == 0 && runtime == uva);
    CUstream a, b;
    OK(cuStreamCreate(&a, CU_STREAM_NON_BLOCKING));
    OK(cuStreamCreate(&b, CU_STREAM_NON_BLOCKING));
    CUmodule module;
    CUfunction add;
    OK(cuModuleLoad(&module, argv[1]));
    OK(cuModuleGetFunction(&add, module, "vector_add"));
    linear();
    rectangles(a);
    registered(a, b);
    graph(context, a, b, add);
    OK(cuModuleUnload(module));
    OK(cuStreamDestroy(b));
    OK(cuStreamDestroy(a));
    OK(cuCtxSetCurrent(NULL));
    OK(cuDevicePrimaryCtxRelease(0));
    puts("PASS CUDA 4.0 lookup and CUDA 7.0 per-thread stream boundary");
    return 0;
}
