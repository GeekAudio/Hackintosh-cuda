#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PTR(p) ((CUdeviceptr)(uintptr_t)(p))
#define HOST(p) ((void *)(uintptr_t)(p))
#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "batch copy line %d failed: %s\n", __LINE__, #x); exit(1); \
} } while (0)
#define EXPECT(call, expected) do { int rc_ = (int)(call); if (rc_ != (int)(expected)) { \
    fprintf(stderr, "%s returned %d, expected %d at line %d\n", #call, rc_, \
            (int)(expected), __LINE__); exit(1); } } while (0)
#define DR(call) EXPECT(call, CUDA_SUCCESS)
#define RT(call) EXPECT(call, cudaSuccess)
#define BAD(call) EXPECT(call, CUDA_ERROR_INVALID_VALUE)
#define ABI(type, bytes, field, offset) \
    _Static_assert(sizeof(type) == (bytes) && offsetof(type, field) == (offset), #type)
ABI(CUmemcpyAttributes, 24, flags, 20);
ABI(struct cudaMemcpyAttributes, 24, flags, 20);
ABI(CUmemcpy3DOperand, 40, op.ptr.layerHeight, 24);
ABI(struct cudaMemcpy3DOperand, 40, op.ptr.layerHeight, 24);
ABI(CUDA_MEMCPY3D_BATCH_OP, 112, srcAccessOrder, 104);
ABI(struct cudaMemcpy3DBatchOp, 112, srcAccessOrder, 104);

static void check_resolver(const char *name, void *direct)
{
    CUdriverProcAddressQueryResult status;
    enum cudaDriverEntryPointQueryResult rt;
    void *legacy = NULL, *ptsz = NULL, *runtime = NULL;
    DR(cuGetProcAddress_v2(name, &legacy, 12079, 0, &status));
    CHECK(!legacy && status == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    DR(cuGetProcAddress_v2(name, &legacy, 12080, CU_GET_PROC_ADDRESS_LEGACY_STREAM, &status));
    CHECK(legacy && status == CU_GET_PROC_ADDRESS_SUCCESS);
    DR(cuGetProcAddress_v2(name, &ptsz, 12080, CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &status));
    CHECK(ptsz && ptsz != legacy && status == CU_GET_PROC_ADDRESS_SUCCESS);
    RT(cudaGetDriverEntryPointByVersion(name, &runtime, 12090,
         CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &rt));
    CHECK(runtime == ptsz && rt == cudaDriverEntryPointSuccess);
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    CHECK(direct == ptsz);
#else
    CHECK(direct == legacy);
#endif
}

static void write_input(void *p)
{
    memset(p, 0x6d, 31);
}

static void linear(CUstream stream, CUstream other)
{
    enum { N = 13, stride = 39, bytes = stride * N };
    unsigned char src[bytes], expected[bytes], actual[bytes];
    memset(expected, 0xa5, bytes);
    for (int i = 0; i < bytes; ++i)
        src[i] = (unsigned char)(i * 23 + 5);
    CUdeviceptr p, q, dst[N], source[N];
    void *rt_src[N], *rt_dst[N];
    size_t sizes[N], indices[] = {0, 4, 9}, fail = 42;
    CUmemcpyAttributes attrs[] = {
        {.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM},
        {.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
         .flags = CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE},
        {.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL}
    };
    struct cudaMemcpyAttributes rt_attrs = {.srcAccessOrder = cudaMemcpySrcAccessOrderStream};
    DR(cuMemAlloc(&p, bytes));
    DR(cuMemAlloc(&q, bytes));
    DR(cuMemsetD8(p, 0xa5, bytes));
    DR(cuMemsetD8(q, 0xa5, bytes));
    for (int i = 0; i < N; ++i) {
        int offset = i * stride + 1;
        sizes[i] = 31 + i % 7;
        src[offset] = (unsigned char)i;
        source[i] = PTR(src + offset);
        dst[i] = p + offset;
        rt_src[i] = HOST(dst[i]);
        rt_dst[i] = HOST(q + offset);
        memcpy(expected + offset, src + offset, sizes[i]);
    }
    DR(cuLaunchHostFunc(stream, write_input, src + 1));
    memset(expected + 1, 0x6d, 31);
    DR(cuMemcpyBatchAsync(dst, source, sizes, N, attrs, indices, 3, &fail, stream));
    memset(src + 9 * stride, 0xee, 4 * stride);
    CUevent event;
    DR(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING));
    DR(cuEventRecord(event, stream));
    DR(cuStreamWaitEvent(other, event, 0));
    RT(cudaMemcpyBatchAsync(rt_dst, rt_src, sizes, N, &rt_attrs, indices, 1, &fail, other));
    DR(cuStreamSynchronize(other));
    DR(cuMemcpyDtoH(actual, q, bytes));
    CHECK(!memcmp(expected, actual, bytes));
    DR(cuEventDestroy(event));
    puts("PASS 13 copies, three attribute groups, stream callback, source lifetime, event and guard bytes");

    DR(cuMemsetD8(p, 0x42, bytes));
    dst[N-1] = p + bytes - 1;
    BAD(cuMemcpyBatchAsync(dst, source, sizes, N, attrs, indices, 3, &fail, stream));
    CHECK(fail == N-1);
    DR(cuStreamSynchronize(stream));
    DR(cuMemcpyDtoH(actual, p, bytes));
    for (int i = 0; i < bytes; ++i)
        CHECK(actual[i] == 0x42);
    attrs[1].srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_INVALID;
    BAD(cuMemcpyBatchAsync(dst, source, sizes, N, attrs, indices, 3, &fail, stream));
    CHECK(fail == 4);
    attrs[1].srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_ANY;
    attrs[1].flags = 2;
    BAD(cuMemcpyBatchAsync(dst, source, sizes, N, attrs, indices, 3, &fail, stream));
    CHECK(fail == 4);
    indices[1] = 0;
    BAD(cuMemcpyBatchAsync(dst, source, sizes, N, attrs, indices, 3, &fail, stream));
    CHECK(fail == SIZE_MAX);
    indices[1] = 4;
    indices[0] = 1;
    EXPECT(cudaMemcpyBatchAsync(rt_dst, rt_src, sizes, N, &rt_attrs, indices, 1, &fail, other),
           cudaErrorInvalidValue);
    CHECK(fail == SIZE_MAX && cudaGetLastError() == cudaErrorInvalidValue);
    indices[0] = 0;
    BAD(cuMemcpyBatchAsync(dst, source, sizes, N, attrs, indices, 1, &fail, CU_STREAM_LEGACY));
    CHECK(fail == SIZE_MAX);
    BAD(cuMemcpyBatchAsync(dst, source, sizes, SIZE_MAX, attrs, indices, 1, &fail, stream));
    CHECK(fail == SIZE_MAX);
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    DR(cuMemcpyBatchAsync(dst, source, sizes, 1, attrs, indices, 1, &fail, NULL));
    RT(cudaMemcpyBatchAsync(rt_dst, rt_src, sizes, 1, &rt_attrs, indices, 1, &fail, NULL));
    DR(cuStreamSynchronize(CU_STREAM_PER_THREAD));
    DR(cuMemcpyDtoH(actual, q + 1, 31));
    CHECK(!memcmp(actual, src + 1, 31));
#else
    BAD(cuMemcpyBatchAsync(dst, source, sizes, 1, attrs, indices, 1, &fail, NULL));
    EXPECT(cudaMemcpyBatchAsync(rt_dst, rt_src, sizes, 1, &rt_attrs, indices, 1, &fail, NULL),
           cudaErrorInvalidValue);
    CHECK(cudaGetLastError() == cudaErrorInvalidValue);
#endif
    DR(cuMemFree(q));
    DR(cuMemFree(p));
    puts("PASS bad group, flags, count and stream handling, exact failure index and no partial write");
}

static void lifetime(CUstream stream)
{
    enum { bytes = 1024 * 1024 + 3 };
    unsigned char *pinned, *received, *cpu = malloc(bytes);
    CHECK(cpu);
    DR(cuMemAllocHost((void **)&pinned, bytes));
    DR(cuMemAllocHost((void **)&received, bytes));
    CUdeviceptr device;
    DR(cuMemAlloc(&device, bytes));
    memset(pinned, 0x39, bytes);
    memset(received, 0x81, bytes);
    memset(cpu, 0x5c, bytes);
    CUdeviceptr src[] = {PTR(pinned), PTR(cpu)};
    CUdeviceptr dst[] = {device, PTR(received)};
    CUmemcpyAttributes attr = {.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL};
    size_t sizes[] = {bytes, bytes}, group = 0, fail;
    DR(cuMemcpyBatchAsync(dst, src, sizes, 2, &attr, &group, 1, &fail, stream));
    /* A pinned source may otherwise be read by a pending GPU copy. */
    memset(pinned, 0xbb, bytes);
    memset(cpu, 0xf1, bytes);
    DR(cuMemcpyDtoH(pinned, device, bytes));
    for (int i = 0; i < bytes; ++i)
        CHECK(pinned[i] == 0x39 && received[i] == 0x5c);
    void *host_dst = received, *gpu_src = HOST(device);
    struct cudaMemcpyAttributes rt_attr = {.srcAccessOrder = cudaMemcpySrcAccessOrderDuringApiCall};
    RT(cudaMemcpyBatchAsync(&host_dst, &gpu_src, sizes, 1, &rt_attr, &group, 1, &fail, stream));
    DR(cuStreamQuery(stream));
    CHECK(!memcmp(pinned, received, bytes));
    DR(cuMemFree(device));
    DR(cuMemFreeHost(pinned));
    DR(cuMemFreeHost(received));
    free(cpu);
    puts("PASS during-call lifetime for pageable, pinned and GPU sources, 1048579 bytes");
}

static void volume(CUstream stream)
{
    enum { W = 17, H = 3, D = 2, pitch = 29, rows = 5, slot = pitch * rows * D,
           bytes = 2 * slot, packed = W * H * D };
    unsigned char src[2 * packed], out[2 * packed], expected[bytes], actual[bytes];
    memset(expected, 0xc3, bytes);
    memset(out, 0, sizeof(out));
    for (int i = 0; i < 2 * packed; ++i)
        src[i] = (unsigned char)(i * 37 + 19);
    CUdeviceptr p;
    DR(cuMemAlloc(&p, bytes));
    DR(cuMemsetD8(p, 0xc3, bytes));
    CUDA_MEMCPY3D_BATCH_OP write[2] = {0};
    struct cudaMemcpy3DBatchOp read[2] = {0};
    for (int i = 0; i < 2; ++i) {
        write[i].src.type = write[i].dst.type = CU_MEMCPY_OPERAND_TYPE_POINTER;
        write[i].src.op.ptr.ptr = PTR(src + i * packed);
        write[i].dst.op.ptr.ptr = p + i * slot + 3;
        write[i].dst.op.ptr.rowLength = pitch;
        write[i].dst.op.ptr.layerHeight = rows;
        write[i].extent = (CUextent3D){W,H,D};
        write[i].srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL;
        read[i].src.type = read[i].dst.type = cudaMemcpyOperandTypePointer;
        read[i].src.op.ptr.ptr = HOST(p + i * slot + 3);
        read[i].src.op.ptr.rowLength = pitch;
        read[i].src.op.ptr.layerHeight = rows;
        read[i].dst.op.ptr.ptr = out + i * packed;
        read[i].extent = (struct cudaExtent){W,H,D};
        read[i].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        for (int z = 0; z < D; ++z)
            for (int y = 0; y < H; ++y)
                memcpy(expected + i * slot + 3 + (z * rows + y) * pitch,
                       src + i * packed + (z * H + y) * W, W);
    }
    size_t fail = 0;
    DR(cuMemcpy3DBatchAsync(2, write, &fail, 0, stream));
    RT(cudaMemcpy3DBatchAsync(2, read, &fail, 0, stream));
    DR(cuStreamSynchronize(stream));
    CHECK(!memcmp(src, out, sizeof(src)));
    DR(cuMemcpyDtoH(actual, p, bytes));
    CHECK(!memcmp(expected, actual, bytes));
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    memset(out, 0, sizeof(out));
    DR(cuMemcpy3DBatchAsync(2, write, &fail, 0, NULL));
    RT(cudaMemcpy3DBatchAsync(2, read, &fail, 0, NULL));
    DR(cuStreamSynchronize(CU_STREAM_PER_THREAD));
    CHECK(!memcmp(src, out, sizeof(src)));
#else
    BAD(cuMemcpy3DBatchAsync(2, write, &fail, 0, NULL));
    EXPECT(cudaMemcpy3DBatchAsync(2, read, &fail, 0, NULL), cudaErrorInvalidValue);
    CHECK(cudaGetLastError() == cudaErrorInvalidValue);
#endif
    memset(out, 0x4b, sizeof(out));
    read[1].src.op.ptr.layerHeight = H-1;
    EXPECT(cudaMemcpy3DBatchAsync(2, read, &fail, 0, stream), cudaErrorInvalidValue);
    CHECK(fail == 1 && cudaGetLastError() == cudaErrorInvalidValue);
    DR(cuStreamSynchronize(stream));
    for (size_t i = 0; i < sizeof(out); ++i)
        CHECK(out[i] == 0x4b);
    BAD(cuMemcpy3DBatchAsync(2, write, &fail, 1, stream));
    CHECK(fail == SIZE_MAX);
    write[1].dst.op.ptr.rowLength = W - 1;
    BAD(cuMemcpy3DBatchAsync(2, write, &fail, 0, stream));
    CHECK(fail == 1);
    write[1].dst.op.ptr.rowLength = SIZE_MAX;
    BAD(cuMemcpy3DBatchAsync(2, write, &fail, 0, stream));
    CHECK(fail == 1);
    write[1].dst.op.ptr.rowLength = pitch;
    write[1].extent.depth = 0;
    BAD(cuMemcpy3DBatchAsync(2, write, &fail, 0, stream));
    CHECK(fail == 1);
    write[1].extent.depth = D;
    write[1].dst.type = CU_MEMCPY_OPERAND_TYPE_ARRAY;
    write[1].dst.op.array.array = (CUarray)(uintptr_t)1;
    EXPECT(cuMemcpy3DBatchAsync(2, write, &fail, 0, stream), CUDA_ERROR_INVALID_HANDLE);
    CHECK(fail == 1);
    DR(cuMemFree(p));
    puts("PASS packed and pitched 3D batch round trip, slice padding, invalid extents and operands");
}

static void graph(CUfunction add, CUstream producer, CUstream consumer)
{
    unsigned int n = 257;
    const size_t bytes = n * sizeof(uint32_t);
    uint32_t *a, *b, *result;
    CUdeviceptr x, y, z;
    DR(cuMemAllocHost((void **)&a, bytes));
    DR(cuMemAllocHost((void **)&b, bytes));
    DR(cuMemAllocHost((void **)&result, bytes + 8));
    DR(cuMemAlloc(&x, bytes));
    DR(cuMemAlloc(&y, bytes));
    DR(cuMemAlloc(&z, bytes));
    void *sources[] = {a,b}, *destinations[] = {HOST(x), HOST(y)};
    size_t sizes[] = {bytes,bytes}, first = 0, fail = 0;
    struct cudaMemcpyAttributes attrs = {.srcAccessOrder = cudaMemcpySrcAccessOrderStream};
    CUDA_MEMCPY3D_BATCH_OP read = {0};
    read.src.type = read.dst.type = CU_MEMCPY_OPERAND_TYPE_POINTER;
    read.src.op.ptr.ptr = z;
    read.dst.op.ptr.ptr = PTR(result + 1);
    read.extent = (CUextent3D){bytes,1,1};
    read.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    CUgraph graph;
    CUgraphExec exec;
    CUevent ready;
    DR(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING));
    DR(cuStreamBeginCapture(producer, CU_STREAM_CAPTURE_MODE_GLOBAL));
    RT(cudaMemcpyBatchAsync(destinations, sources, sizes, 2, &attrs, &first, 1, &fail, producer));
    void *args[] = {&x, &y, &z, &n};
    DR(cuLaunchKernel(add, 5, 1, 1, 64, 1, 1, 0, producer, args, NULL));
    DR(cuMemcpy3DBatchAsync(1, &read, &fail, 0, producer));
    DR(cuStreamEndCapture(producer, &graph));
    size_t nodes = 0;
    DR(cuGraphGetNodes(graph, NULL, &nodes));
    CHECK(nodes == 4);
    DR(cuGraphInstantiateWithFlags(&exec, graph, 0));
    DR(cuGraphDestroy(graph));
    memset(&read, 0, sizeof(read));
    memset(sources, 0, sizeof(sources));
    memset(destinations, 0, sizeof(destinations));
    for (unsigned run = 0; run < 3; ++run) {
        for (unsigned i = 0; i < n; ++i) {
            a[i] = 19 * i + run * 81;
            b[i] = 43 * i + 5 + run;
        }
        memset(result, 0xa5, bytes + 8);
        DR(cuGraphLaunch(exec, producer));
        DR(cuEventRecord(ready, producer));
        DR(cuStreamWaitEvent(consumer, ready, 0));
        DR(cuStreamSynchronize(consumer));
        CHECK(result[0] == 0xa5a5a5a5 && result[n+1] == result[0]);
        for (unsigned i = 0; i < n; ++i)
            CHECK(result[i+1] == a[i] + b[i]);
    }
    DR(cuGraphExecDestroy(exec));
    DR(cuEventDestroy(ready));
    sources[0] = a;
    destinations[0] = HOST(x);
    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderDuringApiCall;
    DR(cuStreamBeginCapture(producer, CU_STREAM_CAPTURE_MODE_GLOBAL));
    EXPECT(cudaMemcpyBatchAsync(destinations, sources, sizes, 1, &attrs, &first, 1, &fail, producer),
           cudaErrorStreamCaptureUnsupported);
    CHECK(fail == 0 && cudaGetLastError() == cudaErrorStreamCaptureUnsupported);
    graph = NULL;
    EXPECT(cuStreamEndCapture(producer, &graph), CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
    CHECK(graph == NULL);
    DR(cuMemFree(z));
    DR(cuMemFree(y));
    DR(cuMemFree(x));
    DR(cuMemFreeHost(result));
    DR(cuMemFreeHost(b));
    DR(cuMemFreeHost(a));
    puts("PASS mixed Runtime/Driver graph, 3 replays, 771 guarded GPU sums, ephemeral capture rejection");
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    DR(cuInit(0));
    CUcontext context;
    DR(cuDevicePrimaryCtxRetain(&context, 0));
    DR(cuCtxSetCurrent(context));
    check_resolver("cuMemcpyBatchAsync", (void *)cuMemcpyBatchAsync);
    check_resolver("cuMemcpy3DBatchAsync", (void *)cuMemcpy3DBatchAsync);
    puts("PASS batch-copy ABI and 12080 legacy/per-thread lookup boundary");
    CUstream a, b;
    DR(cuStreamCreate(&a, CU_STREAM_NON_BLOCKING));
    DR(cuStreamCreate(&b, CU_STREAM_NON_BLOCKING));
    CUmodule module;
    CUfunction add;
    DR(cuModuleLoad(&module, argv[1]));
    DR(cuModuleGetFunction(&add, module, "vector_add"));
    linear(a,b);
    lifetime(a);
    volume(a);
    graph(add,a,b);
    DR(cuModuleUnload(module));
    DR(cuStreamDestroy(a));
    DR(cuStreamDestroy(b));
    DR(cuCtxSetCurrent(NULL));
    DR(cuDevicePrimaryCtxRelease(0));
    return 0;
}
