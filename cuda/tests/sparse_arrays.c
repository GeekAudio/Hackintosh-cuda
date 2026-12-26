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

_Static_assert(sizeof(CUDA_ARRAY_SPARSE_PROPERTIES) == 48 &&
               offsetof(CUDA_ARRAY_SPARSE_PROPERTIES, miptailSize) == 16 &&
               offsetof(CUDA_ARRAY_SPARSE_PROPERTIES, reserved) == 28, "Driver ABI");
_Static_assert(sizeof(struct cudaArraySparseProperties) == 48 &&
               offsetof(struct cudaArraySparseProperties, flags) == 24, "Runtime ABI");

enum { PAGE = 65536, N = 257 };
static CUmemGenericAllocationHandle new_pool(unsigned pages)
{
    CUmemAllocationProp prop = {.type = CU_MEM_ALLOCATION_TYPE_PINNED,
        .location = {.type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0}};
    prop.allocFlags.usage = CU_MEM_CREATE_USAGE_TILE_POOL;
    CUmemGenericAllocationHandle pool;
    DR(cuMemCreate(&pool, pages * PAGE, &prop, 0));
    return pool;
}

static CUarrayMapInfo tile(CUarray array, CUmemGenericAllocationHandle pool,
                           unsigned page, unsigned x)
{
    CUarrayMapInfo op = {0};
    op.resourceType = CU_RESOURCE_TYPE_ARRAY;
    op.resource.array = array;
    op.memOperationType = CU_MEM_OPERATION_TYPE_MAP;
    op.memHandle.memHandle = pool;
    op.offset = page * PAGE;
    op.deviceBitMask = 1;
    op.subresourceType = CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL;
    op.subresource.sparseLevel.offsetX = x;
    op.subresource.sparseLevel.extentWidth = 128;
    op.subresource.sparseLevel.extentHeight = 128;
    op.subresource.sparseLevel.extentDepth = 1;
    return op;
}

static CUarrayMapInfo unmap(CUarrayMapInfo op)
{
    op.memOperationType = CU_MEM_OPERATION_TYPE_UNMAP;
    op.memHandle.memHandle = 0;
    op.offset = 0;
    return op;
}

static void graph_copy(cudaArray_t a, CUstream stream, CUarrayMapInfo op)
{
    uint32_t *in, *out;
    RT(cudaMallocHost((void **)&in, 64));
    RT(cudaMallocHost((void **)&out, 64));
    CUgraph graph;
    CUgraphExec exec;
    DR(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    RT(cudaMemcpy2DToArrayAsync(a, 124*4, 7, in, 32, 32, 2, cudaMemcpyDefault, stream));
    RT(cudaMemcpy2DFromArrayAsync(out, 32, a, 124*4, 7, 32, 2, cudaMemcpyDefault, stream));
    DR(cuStreamEndCapture(stream, &graph));
    DR(cuGraphInstantiateWithFlags(&exec, graph, 0));
    DR(cuGraphDestroy(graph));
    for (unsigned i = 0; i < 3; ++i) {
        if (i == 1) {
            CUarrayMapInfo remove = unmap(op);
            DR(cuMemMapArrayAsync(&remove, 1, stream));
            EXPECT(cuGraphLaunch(exec, stream), CUDA_ERROR_NOT_MAPPED);
            DR(cuMemMapArrayAsync(&op, 1, stream));
        }
        for (unsigned j = 0; j < 16; ++j)
            in[j] = 100*i+j;
        DR(cuGraphLaunch(exec, stream));
        DR(cuStreamSynchronize(stream));
        CHECK(!memcmp(in, out, 64));
    }
    DR(cuGraphExecDestroy(exec));
    RT(cudaFreeHost(out));
    RT(cudaFreeHost(in));
    puts("PASS graph replay across tile boundaries, missing page and rebind");
}

static void test_tiles(CUfunction add, CUstream stream, CUstream observer)
{
    struct cudaChannelFormatDesc fmt = cudaCreateChannelDesc(32,0,0,0,cudaChannelFormatKindUnsigned);
    cudaArray_t a;
    RT(cudaMallocArray(&a, &fmt, N, 128, 0));
    CUDA_ARRAY_SPARSE_PROPERTIES props = {.flags = 33};
    BAD(cuArrayGetSparseProperties(&props, (CUarray)a));
    CHECK(props.flags == 33);
    RT(cudaFreeArray(a));
    RT(cudaMallocArray(&a, &fmt, N, 128, cudaArraySparse));
    DR(cuArrayGetSparseProperties(&props, (CUarray)a));
    struct cudaArraySparseProperties rt;
    RT(cudaArrayGetSparseProperties(&rt, a));
    CHECK(!memcmp(&props,&rt,offsetof(CUDA_ARRAY_SPARSE_PROPERTIES,reserved) + sizeof(props.reserved)));
    CHECK(props.tileExtent.width == 128 && props.tileExtent.height == 128 &&
          props.tileExtent.depth == 1 && !props.miptailFirstLevel && !props.miptailSize && !props.flags);
    CUmemGenericAllocationHandle pool = new_pool(3);
    CUarrayMapInfo ops[] = {tile((CUarray)a,pool,2,128),tile((CUarray)a,pool,0,0),
                            tile((CUarray)a,pool,1,256)};
    CUarrayMapInfo bad[] = {ops[0],ops[0]};
    BAD(cuMemMapArrayAsync(bad,2,stream));
    bad[1] = ops[2];
    bad[1].subresource.sparseLevel.offsetX++;
    BAD(cuMemMapArrayAsync(bad,2,stream));
    bad[1] = ops[2];
    bad[1].offset = 3*PAGE;
    BAD(cuMemMapArrayAsync(bad,2,stream));
    DR(cuMemMapArrayAsync(ops,2,stream));
    EXPECT(cuMemMapArrayAsync(ops,1,stream),CUDA_ERROR_ALREADY_MAPPED);
    EXPECT(cuArrayDestroy((CUarray)a),CUDA_ERROR_ARRAY_IS_MAPPED);
    size_t bytes = N*4;
    uint32_t in[N], readback[N], marker = 0x1234abcd;
    for (unsigned i=0; i<N; ++i)
        in[i] = 43*i + 7;
    RT(cudaMemcpy2DToArray(a,0,0,&marker,4,4,1,cudaMemcpyDefault));
    EXPECT(cudaMemcpy2DToArray(a,0,0,in,bytes,bytes,1,cudaMemcpyDefault),cudaErrorNotMapped);
    CHECK(cudaGetLastError() == cudaErrorNotMapped);
    RT(cudaMemcpy2DFromArray(readback,4,a,0,0,4,1,cudaMemcpyDefault));
    CHECK(readback[0] == marker);
    DR(cuMemMapArrayAsync(&ops[2],1,stream));
    RT(cudaMemcpy2DToArrayAsync(a,0,0,in,bytes,bytes,1,cudaMemcpyDefault,stream));
    CUdeviceptr x, y;
    DR(cuMemAlloc(&x, bytes));
    DR(cuMemAlloc(&y, bytes));
    RT(cudaMemcpy2DFromArrayAsync((void *)(uintptr_t)x,bytes,a,0,0,bytes,1,cudaMemcpyDefault,stream));
    unsigned int n = N;
    void *args[] = {&x,&x,&y,&n};
    DR(cuLaunchKernel(add,5,1,1,64,1,1,0,stream,args,NULL));
    RT(cudaMemcpy2DToArrayAsync(a,0,1,(void *)(uintptr_t)y,bytes,bytes,1,
                                 cudaMemcpyDeviceToDevice,stream));
    CUevent ready;
    DR(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING));
    DR(cuEventRecord(ready,stream));
    DR(cuStreamWaitEvent(observer,ready,0));
    RT(cudaMemcpy2DFromArrayAsync(readback,bytes,a,0,1,bytes,1,cudaMemcpyDefault,observer));
    DR(cuStreamSynchronize(observer));
    for (unsigned i=0; i<N; ++i)
        CHECK(readback[i] == in[i]*2);
    DR(cuEventDestroy(ready));

    DR(cuMemFree(x));
    DR(cuMemFree(y));
    CUarrayMapInfo remove[] = {unmap(ops[0]),unmap(ops[1]),unmap(ops[2])};
    DR(cuMemMapArrayAsync(remove,2,observer));
    ops[0].offset = 0;
    ops[1].offset = 2*PAGE;
    DR(cuMemMapArrayAsync(ops,2,stream));
    RT(cudaMemcpy2DFromArray(readback,bytes,a,0,0,bytes,1,cudaMemcpyDefault));
    for (unsigned i=0; i<256; ++i)
        CHECK(readback[i] == in[i^128]);
    CHECK(readback[256] == in[256]);
    puts("PASS atomic validation, GPU vector_add, event handoff, partial edge and pool page swap");
    graph_copy(a,stream,ops[0]);
    DR(cuMemRelease(pool));
    DR(cuMemMapArrayAsync(remove,3,stream));
    EXPECT(cuMemMapArrayAsync(remove,1,stream),CUDA_ERROR_NOT_MAPPED);
    RT(cudaFreeArray(a));
    EXPECT(cuArrayGetSparseProperties(&props,(CUarray)a),CUDA_ERROR_INVALID_HANDLE);
    RT(cudaMallocArray(&a,&fmt,32,4,cudaArraySparse));
    RT(cudaArrayGetSparseProperties(&rt,a));
    CHECK(rt.miptailSize == PAGE && rt.miptailFirstLevel == 0 &&
          rt.flags == cudaArraySparsePropertiesSingleMipTail);
    RT(cudaFreeArray(a));
}

static void test_volume(void)
{
    CUDA_ARRAY3D_DESCRIPTOR d = {64,64,32,CU_AD_FORMAT_UNSIGNED_INT32,1,CUDA_ARRAY3D_SPARSE};
    CUarray a;
    DR(cuArray3DCreate(&a,&d));
    CUDA_ARRAY_SPARSE_PROPERTIES props;
    DR(cuArrayGetSparseProperties(&props,a));
    CHECK(props.tileExtent.width == 32 && props.tileExtent.height == 32 && props.tileExtent.depth == 16);
    CUmemGenericAllocationHandle pool = new_pool(8);
    CUarrayMapInfo op = tile(a,pool,0,0);
    op.subresource.sparseLevel.extentWidth = 64;
    op.subresource.sparseLevel.extentHeight = 64;
    op.subresource.sparseLevel.extentDepth = 32;
    DR(cuMemMapArrayAsync(&op,1,NULL));
    uint32_t in[12], out[12] = {0};
    for (unsigned i=0; i<12; ++i)
        in[i] = i+93;
    struct cudaMemcpy3DParms upload = {
        .srcPtr = {in,12,12,2}, .dstArray = (cudaArray_t)a, .dstPos = {31,31,15},
        .extent = {3,2,2}, .kind = cudaMemcpyHostToDevice
    };
    RT(cudaMemcpy3D(&upload));
    struct cudaMemcpy3DParms transfer = {
        .srcArray = (cudaArray_t)a, .srcPos = {31,31,15},
        .dstArray = (cudaArray_t)a, .dstPos = {30,9,5},
        .extent = {3,2,2}, .kind = cudaMemcpyDeviceToDevice
    };
    RT(cudaMemcpy3D(&transfer));
    struct cudaMemcpy3DParms download = {
        .srcArray = (cudaArray_t)a, .srcPos = {30,9,5}, .dstPtr = {out,12,12,2},
        .extent = {3,2,2}, .kind = cudaMemcpyDeviceToHost
    };
    RT(cudaMemcpy3D(&download));
    CHECK(!memcmp(in,out,sizeof(in)));
    op = unmap(op);
    DR(cuMemMapArrayAsync(&op,1,NULL));
    DR(cuMemRelease(pool));
    DR(cuArrayDestroy(a));
    puts("PASS 3D volume across eight tiles and array copy with shifted boundaries");
}

static void test_layers(void)
{
    struct cudaChannelFormatDesc fmt = cudaCreateChannelDesc(32,0,0,0,cudaChannelFormatKindUnsigned);
    cudaMipmappedArray_t parent;
    RT(cudaMallocMipmappedArray(&parent,&fmt,(struct cudaExtent){256,256,4},5,
                                cudaArraySparse | cudaArrayLayered));
    CUDA_ARRAY_SPARSE_PROPERTIES props;
    DR(cuMipmappedArrayGetSparseProperties(&props,(CUmipmappedArray)parent));
    struct cudaArraySparseProperties rt;
    RT(cudaMipmappedArrayGetSparseProperties(&rt,parent));
    CHECK(!memcmp(&props,&rt,44));
    CHECK(props.miptailFirstLevel == 2 && props.miptailSize == 2*PAGE &&
          props.flags == CU_ARRAY_SPARSE_PROPERTIES_SINGLE_MIPTAIL);
    cudaArray_t levels[5];
    for (unsigned i=0; i<5; ++i) {
        RT(cudaGetMipmappedArrayLevel(&levels[i],parent,i));
        BAD(cuArrayGetSparseProperties(&props,(CUarray)levels[i]));
    }
    CUmemGenericAllocationHandle pool = new_pool(3);
    CUarrayMapInfo ops[2] = {tile(NULL,pool,0,0),tile(NULL,pool,1,0)};
    for (int i=0; i<2; ++i) {
        ops[i].resourceType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
        ops[i].resource.mipmap = (CUmipmappedArray)parent;
    }
    ops[0].subresource.sparseLevel.level = 1;
    ops[0].subresource.sparseLevel.layer = 4;
    BAD(cuMemMapArrayAsync(ops,1,NULL));
    ops[0].subresource.sparseLevel.layer = 2;
    ops[1].subresourceType = CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_MIPTAIL;
    memset(&ops[1].subresource,0,sizeof(ops[1].subresource));
    ops[1].subresource.miptail.offset = PAGE;
    ops[1].subresource.miptail.size = PAGE;
    ops[1].subresource.miptail.layer = 1;
    BAD(cuMemMapArrayAsync(ops,2,NULL));
    ops[1].subresource.miptail.layer = 0;
    DR(cuMemMapArrayAsync(ops,2,NULL));
    uint32_t in = 77, out = 0;
    struct cudaMemcpy3DParms upload = {
        .srcPtr = {&in,4,4,1}, .dstArray = levels[1], .dstPos = {0,0,1},
        .extent = {1,1,1}, .kind = cudaMemcpyHostToDevice
    };
    EXPECT(cudaMemcpy3D(&upload),cudaErrorNotMapped);
    CHECK(cudaGetLastError() == cudaErrorNotMapped);
    upload.dstPos.z = 2;
    RT(cudaMemcpy3D(&upload));
    upload.dstArray = levels[2];
    EXPECT(cudaMemcpy3D(&upload),cudaErrorNotMapped);
    CHECK(cudaGetLastError() == cudaErrorNotMapped);
    upload.dstArray = levels[4];
    in = 91;
    RT(cudaMemcpy3D(&upload));
    struct cudaMemcpy3DParms download = {
        .srcArray = levels[1], .srcPos = {0,0,2}, .dstPtr = {&out,4,4,1},
        .extent = {1,1,1}, .kind = cudaMemcpyDeviceToHost
    };
    RT(cudaMemcpy3D(&download));
    CHECK(out == 77);
    download.srcArray = levels[4];
    RT(cudaMemcpy3D(&download));
    CHECK(out == 91);
    ops[0] = unmap(ops[0]);
    ops[1] = unmap(ops[1]);
    DR(cuMemMapArrayAsync(ops,2,NULL));
    DR(cuMemRelease(pool));
    RT(cudaFreeMipmappedArray(parent));
    puts("PASS independent layers, child rejection and partial two-page mip tail");
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    DR(cuInit(0));
    CUcontext primary;
    DR(cuDevicePrimaryCtxRetain(&primary,0));
    DR(cuCtxSetCurrent(primary));
    resolve("cuArrayGetSparseProperties",11010,(void *)cuArrayGetSparseProperties,0);
    resolve("cuMipmappedArrayGetSparseProperties",11010,(void *)cuMipmappedArrayGetSparseProperties,0);
    int enabled;
    DR(cuDeviceGetAttribute(&enabled,CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED,0));
    CHECK(enabled == 1);
    RT(cudaDeviceGetAttribute(&enabled,cudaDevAttrSparseCudaArraySupported,0));
    CHECK(enabled == 1);
    struct cudaDeviceProp prop;
    RT(cudaGetDeviceProperties(&prop,0));
    CHECK(prop.sparseCudaArraySupported == 1);
    printf("PASS sparse properties ABI, resolver and capability on %s\n",prop.name);
    CUstream a,b;
    DR(cuStreamCreate(&a,CU_STREAM_NON_BLOCKING));
    DR(cuStreamCreate(&b,CU_STREAM_NON_BLOCKING));
    CUmodule module;
    CUfunction add;
    DR(cuModuleLoad(&module, argv[1]));
    DR(cuModuleGetFunction(&add, module, "vector_add"));
    test_tiles(add,a,b);
    test_volume();
    test_layers();
    DR(cuModuleUnload(module));
    DR(cuStreamDestroy(b));
    DR(cuStreamDestroy(a));
    DR(cuCtxSetCurrent(NULL));
    DR(cuDevicePrimaryCtxRelease(0));
    return 0;
}
