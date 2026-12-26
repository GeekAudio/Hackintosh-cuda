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
_Static_assert(sizeof(CUDA_ARRAY_MEMORY_REQUIREMENTS) == 32, "Driver requirements ABI");
_Static_assert(sizeof(struct cudaArrayMemoryRequirements) == 32, "Runtime requirements ABI");
_Static_assert(sizeof(CUarrayMapInfo) == 96 && offsetof(CUarrayMapInfo, resource) == 8 &&
               offsetof(CUarrayMapInfo, memOperationType) == 56 &&
               offsetof(CUarrayMapInfo, memHandle) == 64 &&
               offsetof(CUarrayMapInfo, offset) == 72 &&
               offsetof(CUarrayMapInfo, deviceBitMask) == 80, "CUDA array map ABI");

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

static size_t shrink(size_t value, unsigned int level)
{
    return !value ? 0 : (value >> level) ? value >> level : 1;
}

static void shape(size_t w, size_t h, size_t d, unsigned int flags,
                  unsigned int requested, unsigned int count)
{
    struct cudaChannelFormatDesc fmt = cudaCreateChannelDesc(16,16,0,0,cudaChannelFormatKindUnsigned);
    cudaMipmappedArray_t parent;
    RT(cudaMallocMipmappedArray(&parent, &fmt, (struct cudaExtent){w,h,d}, requested, flags));
    CUarray levels[32];
    for (unsigned int i = 0; i < count; ++i) {
        DR(cuMipmappedArrayGetLevel(&levels[i], (CUmipmappedArray)parent, i));
        cudaArray_t again;
        RT(cudaGetMipmappedArrayLevel(&again, parent, i));
        CHECK(levels[i] && levels[i] == (CUarray)again);
        if (i)
            CHECK(levels[i] != levels[i-1]);
        CUDA_ARRAY3D_DESCRIPTOR desc;
        DR(cuArray3DGetDescriptor(&desc, levels[i]));
        size_t z = (flags & (cudaArrayLayered | cudaArrayCubemap)) ? d : shrink(d, i);
        CHECK(desc.Width == shrink(w,i) && desc.Height == shrink(h,i) &&
              desc.Depth == z && desc.Flags == flags &&
              desc.NumChannels == 2 && desc.Format == CU_AD_FORMAT_UNSIGNED_INT16);
        EXPECT(cuArrayDestroy(levels[i]), CUDA_ERROR_INVALID_HANDLE);
        uint32_t marker = 0xfeda0000u + i;
        RT(cudaMemcpy2DToArray(again, 0, 0, &marker, 4, 4, 1, cudaMemcpyHostToDevice));
    }
    for (unsigned int i = 0; i < count; ++i) {
        uint32_t actual = 0;
        RT(cudaMemcpy2DFromArray(&actual, 4, (cudaArray_t)levels[i], 0, 0, 4, 1, cudaMemcpyDefault));
        CHECK(actual == 0xfeda0000u + i);
    }
    CUarray guard = levels[0];
    BAD(cuMipmappedArrayGetLevel(&guard, (CUmipmappedArray)parent, count));
    CHECK(guard == levels[0]);
    struct cudaArrayMemoryRequirements req = {.size = 99};
    EXPECT(cudaMipmappedArrayGetMemoryRequirements(&req, parent, 0), cudaErrorInvalidValue);
    CHECK(req.size == 99 && cudaGetLastError() == cudaErrorInvalidValue);
    DR(cuMipmappedArrayDestroy((CUmipmappedArray)parent));
    CUDA_ARRAY3D_DESCRIPTOR desc;
    for (unsigned int i = 0; i < count; ++i)
        EXPECT(cuArray3DGetDescriptor(&desc, levels[i]), CUDA_ERROR_INVALID_HANDLE);
    EXPECT(cuMipmappedArrayGetLevel(&guard, (CUmipmappedArray)parent, 0), CUDA_ERROR_INVALID_HANDLE);
    EXPECT(cuMipmappedArrayDestroy((CUmipmappedArray)parent), CUDA_ERROR_INVALID_HANDLE);
}

static void owner_and_graph(CUcontext primary, CUstream stream)
{
    CUDA_ARRAY3D_DESCRIPTOR desc = {32,8,0,CU_AD_FORMAT_FLOAT,1,0};
    CUmipmappedArray parent, transient;
    CUarray level;
    DR(cuMipmappedArrayCreate(&parent, &desc, 4));
    CUcontext other;
    DR(cuCtxCreate_v2(&other, 0, 0));
    EXPECT(cuMipmappedArrayGetLevel(&level, parent, 0), CUDA_ERROR_INVALID_CONTEXT);
    EXPECT(cuMipmappedArrayDestroy(parent), CUDA_ERROR_INVALID_CONTEXT);
    DR(cuMipmappedArrayCreate(&transient, &desc, 3));
    DR(cuCtxDestroy(other));
    DR(cuCtxSetCurrent(primary));
    EXPECT(cuMipmappedArrayGetLevel(&level, transient, 0), CUDA_ERROR_INVALID_HANDLE);
    DR(cuMipmappedArrayGetLevel(&level, parent, 2));
    float *in, *out;
    RT(cudaMallocHost((void **)&in, 64));
    RT(cudaMallocHost((void **)&out, 64));
    CUgraph graph;
    CUgraphExec exec;
    DR(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    RT(cudaMemcpy2DToArrayAsync((cudaArray_t)level, 0, 0, in, 32, 32, 2, cudaMemcpyDefault, stream));
    RT(cudaMemcpy2DFromArrayAsync(out, 32, (cudaArray_t)level, 0, 0, 32, 2, cudaMemcpyDefault, stream));
    DR(cuStreamEndCapture(stream, &graph));
    DR(cuGraphInstantiateWithFlags(&exec, graph, 0));
    DR(cuGraphDestroy(graph));
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 16; ++j)
            in[j] = (float)(i*64+j);
        DR(cuGraphLaunch(exec, stream));
        DR(cuStreamSynchronize(stream));
        CHECK(!memcmp(in, out, 64));
    }
    RT(cudaFreeMipmappedArray((cudaMipmappedArray_t)parent));
    DR(cuMipmappedArrayCreate(&parent, &desc, 4));
    memset(out, 0x21, 64);
    CHECK(cuGraphLaunch(exec, stream) != CUDA_SUCCESS);
    DR(cuStreamSynchronize(stream));
    for (int j=0; j<64; ++j)
        CHECK(((unsigned char *)out)[j] == 0x21);
    DR(cuGraphExecDestroy(exec));
    DR(cuMipmappedArrayDestroy(parent));
    RT(cudaFreeHost(in));
    RT(cudaFreeHost(out));
    puts("PASS mipmap ownership, context teardown, 3 graph replays and stale level rejection");
}

static void map_test(CUfunction add, CUstream stream, CUstream observer)
{
    enum { N = 257, bytes = N * sizeof(uint32_t) };
    int supported, runtime;
    DR(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED, 0));
    RT(cudaDeviceGetAttribute(&runtime, cudaDevAttrDeferredMappingCudaArraySupported, 0));
    CHECK(runtime == supported);
    struct cudaDeviceProp props;
    RT(cudaGetDeviceProperties(&props, 0));
    CHECK(props.deferredMappingCudaArraySupported == supported);
    if (!supported) {
        puts("SKIP deferred arrays require NVK sparse binding");
        return;
    }
    struct cudaChannelFormatDesc fmt = cudaCreateChannelDesc(32,0,0,0,cudaChannelFormatKindUnsigned);
    cudaArray_t a, ordinary;
    RT(cudaMallocArray(&ordinary, &fmt, N, 9, 0));
    struct cudaArrayMemoryRequirements invalid = {.size = 19, .alignment = 5};
    EXPECT(cudaArrayGetMemoryRequirements(&invalid, ordinary, 0), cudaErrorInvalidValue);
    CHECK(invalid.size == 19 && invalid.alignment == 5 && cudaGetLastError() == cudaErrorInvalidValue);
    RT(cudaFreeArray(ordinary));
    RT(cudaMallocArray(&a, &fmt, N, 9, cudaArrayDeferredMapping));
    CUDA_ARRAY3D_DESCRIPTOR desc = {513,33,0,CU_AD_FORMAT_UNSIGNED_INT32,1,CUDA_ARRAY3D_DEFERRED_MAPPING};
    CUmipmappedArray parent;
    DR(cuMipmappedArrayCreate(&parent, &desc, 5));
    CUarray b, tail;
    DR(cuMipmappedArrayGetLevel(&b, parent, 0));
    DR(cuMipmappedArrayGetLevel(&tail, parent, 4));
    CUDA_ARRAY_MEMORY_REQUIREMENTS ar, mr;
    struct cudaArrayMemoryRequirements rt;
    DR(cuArrayGetMemoryRequirements(&ar, (CUarray)a, 0));
    BAD(cuArrayGetMemoryRequirements(NULL, (CUarray)a, 0));
    BAD(cuArrayGetMemoryRequirements(&mr, tail, 0));
    EXPECT(cuArrayGetMemoryRequirements(&mr, (CUarray)a, 1), CUDA_ERROR_INVALID_DEVICE);
    RT(cudaArrayGetMemoryRequirements(&rt, a, 0));
    CHECK(!memcmp(&ar, &rt, sizeof(ar)) && ar.size == ar.alignment && ar.size >= bytes*9);
    DR(cuMipmappedArrayGetMemoryRequirements(&mr, parent, 0));
    RT(cudaMipmappedArrayGetMemoryRequirements(&rt, (cudaMipmappedArray_t)parent, 0));
    CHECK(!memcmp(&mr, &rt, sizeof(mr)) && mr.alignment == ar.alignment &&
          mr.size >= 513*33*4 && mr.size % mr.alignment == 0);
    for (unsigned i=0; i<4; ++i)
        CHECK(!ar.reserved[i] && !mr.reserved[i]);
    uint32_t in[N], readback[N];
    for (unsigned i=0; i<N; ++i)
        in[i] = 43*i + 7;
    EXPECT(cudaMemcpy2DToArray(a,0,0,in,bytes,bytes,1,cudaMemcpyDefault), cudaErrorNotMapped);
    CHECK(cudaGetLastError() == cudaErrorNotMapped);
    CUmemAllocationProp prop = {.type = CU_MEM_ALLOCATION_TYPE_PINNED,
        .location = {.type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0}};
    prop.allocFlags.usage = CU_MEM_CREATE_USAGE_TILE_POOL;
    size_t page;
    DR(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CHECK(page == ar.alignment);
    CUmemGenericAllocationHandle pool;
    DR(cuMemCreate(&pool, ar.size + mr.size, &prop, 0));
    CUmemAllocationProp queried;
    DR(cuMemGetAllocationPropertiesFromHandle(&queried, pool));
    CHECK(queried.allocFlags.usage == CU_MEM_CREATE_USAGE_TILE_POOL);
    CUdeviceptr reserved;
    DR(cuMemAddressReserve(&reserved, ar.size + mr.size, 0, 0, 0));
    BAD(cuMemMap(reserved, ar.size + mr.size, 0, pool, 0));
    DR(cuMemAddressFree(reserved, ar.size + mr.size));
    CUarrayMapInfo ops[2] = {0};
    ops[0].resourceType = CU_RESOURCE_TYPE_ARRAY;
    ops[0].resource.array = (CUarray)a;
    ops[1].resourceType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
    ops[1].resource.mipmap = parent;
    for (unsigned i=0; i<2; ++i) {
        ops[i].memOperationType = CU_MEM_OPERATION_TYPE_MAP;
        ops[i].memHandleType = CU_MEM_HANDLE_TYPE_GENERIC;
        ops[i].memHandle.memHandle = pool;
        ops[i].deviceBitMask = 1;
    }
    ops[1].offset = 1;
    BAD(cuMemMapArrayAsync(ops, 2, stream));
    ops[1].offset = 2*ar.size;
    BAD(cuMemMapArrayAsync(ops, 2, stream));
    ops[1].offset = ar.size;
    ops[1].reserved[1] = 1;
    BAD(cuMemMapArrayAsync(ops, 2, stream));
    ops[1].reserved[1] = 0;
    ops[1].deviceBitMask = 2;
    BAD(cuMemMapArrayAsync(ops, 2, stream));
    ops[1].deviceBitMask = 1;
    CUarrayMapInfo duplicate[] = {ops[0],ops[0]};
    BAD(cuMemMapArrayAsync(duplicate, 2, stream));
    EXPECT(cudaMemcpy2DToArray(a,0,0,in,bytes,bytes,1,cudaMemcpyDefault), cudaErrorNotMapped);
    CHECK(cudaGetLastError() == cudaErrorNotMapped);
    CUarrayMapInfo child = ops[0];
    child.resource.array = b;
    BAD(cuMemMapArrayAsync(&child, 1, stream));
    DR(cuMemMapArrayAsync(ops, 2, stream));
    EXPECT(cuMemMapArrayAsync(ops, 1, stream), CUDA_ERROR_ALREADY_MAPPED);
    EXPECT(cuMipmappedArrayDestroy(parent), CUDA_ERROR_ARRAY_IS_MAPPED);
    EXPECT(cudaFreeArray(a), cudaErrorArrayIsMapped);
    CHECK(cudaGetLastError() == cudaErrorArrayIsMapped);
    RT(cudaMemcpy2DToArrayAsync(a,0,0,in,bytes,bytes,1,cudaMemcpyDefault,stream));
    uint32_t marker = 0xe1d2c3b4;
    RT(cudaMemcpy2DToArrayAsync((cudaArray_t)tail,0,0,&marker,4,4,1,cudaMemcpyDefault,stream));
    CUdeviceptr x, y;
    DR(cuMemAlloc(&x, bytes));
    DR(cuMemAlloc(&y, bytes));
    RT(cudaMemcpy2DFromArrayAsync((void *)(uintptr_t)x,bytes,a,0,0,bytes,1,cudaMemcpyDefault,stream));
    unsigned int n = N;
    void *args[] = {&x,&x,&y,&n};
    DR(cuLaunchKernel(add,5,1,1,64,1,1,0,stream,args,NULL));
    RT(cudaMemcpy2DToArrayAsync((cudaArray_t)b,0,0,(void *)(uintptr_t)y,bytes,bytes,1,
                                 cudaMemcpyDeviceToDevice,stream));
    CUevent ready;
    DR(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING));
    DR(cuEventRecord(ready,stream));
    DR(cuStreamWaitEvent(observer,ready,0));
    RT(cudaMemcpy2DFromArrayAsync(readback,bytes,(cudaArray_t)b,0,0,bytes,1,cudaMemcpyDefault,observer));
    DR(cuStreamSynchronize(observer));
    for (unsigned i=0; i<N; ++i)
        CHECK(readback[i] == in[i]*2);
    DR(cuEventDestroy(ready));
    DR(cuMemFree(y));
    DR(cuMemFree(x));
    CUarrayMapInfo unmap[2] = {ops[0],ops[1]};
    for (unsigned i=0; i<2; ++i) {
        unmap[i].memOperationType = CU_MEM_OPERATION_TYPE_UNMAP;
        unmap[i].memHandle.memHandle = 0;
        unmap[i].offset = 0;
    }
    unmap[1].flags = 1;
    BAD(cuMemMapArrayAsync(unmap,2,observer));
    RT(cudaMemcpy2DFromArray(readback,bytes,a,0,0,bytes,1,cudaMemcpyDefault));
    CHECK(!memcmp(readback, in, bytes));
    unmap[1].flags = 0;
    DR(cuMemMapArrayAsync(unmap,2,observer));
    EXPECT(cuMemMapArrayAsync(unmap,1,observer), CUDA_ERROR_NOT_MAPPED);
    EXPECT(cudaMemcpy2DFromArray(readback,bytes,a,0,0,bytes,1,cudaMemcpyDefault), cudaErrorNotMapped);
    CHECK(cudaGetLastError() == cudaErrorNotMapped);
    DR(cuMemMapArrayAsync(ops,2,NULL));
    DR(cuMemRelease(pool));
    RT(cudaMemcpy2DFromArray(readback,bytes,a,0,0,bytes,1,cudaMemcpyDefault));
    CHECK(!memcmp(readback, in, bytes));
    uint32_t actual;
    RT(cudaMemcpy2DFromArray(&actual,4,(cudaArray_t)tail,0,0,4,1,cudaMemcpyDefault));
    CHECK(actual == marker);
    RT(cudaMemcpy2DFromArray(readback,bytes,(cudaArray_t)b,0,0,bytes,1,cudaMemcpyDefault));
    for (unsigned i=0; i<N; ++i)
        CHECK(readback[i] == in[i]*2);
    DR(cuMemMapArrayAsync(unmap,2,stream));
    EXPECT(cuMemMapArrayAsync(ops,1,stream), CUDA_ERROR_INVALID_HANDLE);
    puts("PASS tile pool isolation, capability queries, invalid map/unmap batches preserve state");
    RT(cudaFreeArray(a));
    DR(cuMipmappedArrayDestroy(parent));
    printf("PASS deferred tile pool offset=%zu bytes, mipmap=%zu bytes, 257 RTX sums, event, unmap/remap and released handle\n",
           ar.size, mr.size);
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    DR(cuInit(0));
    CUcontext primary;
    DR(cuDevicePrimaryCtxRetain(&primary,0));
    DR(cuCtxSetCurrent(primary));
    resolve("cuMipmappedArrayCreate",5000,(void *)cuMipmappedArrayCreate,0);
    resolve("cuMipmappedArrayGetLevel",5000,(void *)cuMipmappedArrayGetLevel,0);
    resolve("cuMipmappedArrayDestroy",5000,(void *)cuMipmappedArrayDestroy,0);
    resolve("cuArrayGetMemoryRequirements",11060,(void *)cuArrayGetMemoryRequirements,0);
    resolve("cuMipmappedArrayGetMemoryRequirements",11060,(void *)cuMipmappedArrayGetMemoryRequirements,0);
    resolve("cuMemMapArrayAsync",11010,(void *)cuMemMapArrayAsync,1);
    shape(17,0,0,0,0,1);
    shape(17,0,0,0,99,5);
    shape(15,9,0,0,4,4);
    shape(7,5,17,0,99,5);
    shape(7,0,13,cudaArrayLayered,99,3);
    shape(3,5,9,cudaArrayLayered,99,3);
    shape(4,4,6,cudaArrayCubemap,99,3);
    shape(4,4,12,cudaArrayCubemap | cudaArrayLayered,99,3);
    puts("PASS ABI, 8 mipmap shapes, clamping, level isolation and fixed layer counts");
    CUstream a,b;
    DR(cuStreamCreate(&a,CU_STREAM_NON_BLOCKING));
    DR(cuStreamCreate(&b,CU_STREAM_NON_BLOCKING));
    CUmodule module;
    CUfunction add;
    DR(cuModuleLoad(&module, argv[1]));
    DR(cuModuleGetFunction(&add, module, "vector_add"));
    owner_and_graph(primary,a);
    map_test(add,a,b);
    DR(cuModuleUnload(module));
    DR(cuStreamDestroy(b));
    DR(cuStreamDestroy(a));
    DR(cuCtxSetCurrent(NULL));
    DR(cuDevicePrimaryCtxRelease(0));
    return 0;
}
