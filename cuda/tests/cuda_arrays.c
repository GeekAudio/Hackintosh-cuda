#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "array check at line %d: %s\n", __LINE__, #x); exit(1); \
} } while (0)
#define EXPECT(call, expected) do { int rc_ = (int)(call); if (rc_ != (int)(expected)) { \
    fprintf(stderr, "%s returned %d, expected %d at line %d\n", #call, rc_, \
            (int)(expected), __LINE__); exit(1); } } while (0)
#define DR(call) EXPECT(call, CUDA_SUCCESS)
#define RT(call) EXPECT(call, cudaSuccess)
#define BAD(call) EXPECT(call, CUDA_ERROR_INVALID_VALUE)
#define PTR(p) ((CUdeviceptr)(uintptr_t)(p))
_Static_assert(sizeof(CUDA_ARRAY_DESCRIPTOR) == 24, "2D descriptor ABI");
_Static_assert(sizeof(CUDA_ARRAY3D_DESCRIPTOR) == 40, "3D descriptor ABI");
_Static_assert(sizeof(struct cudaChannelFormatDesc) == 20, "channel descriptor ABI");

static void resolve(const char *name, int version, void *direct, int stream)
{
    void *legacy, *ptds, *runtime;
    CUdriverProcAddressQueryResult status;
    enum cudaDriverEntryPointQueryResult rt;
    DR(cuGetProcAddress_v2(name, &legacy, version - 1, 0, &status));
    CHECK(!legacy && status == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    DR(cuGetProcAddress_v2(name, &legacy, version, CU_GET_PROC_ADDRESS_LEGACY_STREAM, &status));
    CHECK(legacy && status == CU_GET_PROC_ADDRESS_SUCCESS);
    DR(cuGetProcAddress_v2(name, &ptds, 7000, CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &status));
    CHECK(ptds && (ptds != legacy) == stream);
    RT(cudaGetDriverEntryPointByVersion(name, &runtime, 12090,
         CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &rt));
    CHECK(runtime == ptds && rt == cudaDriverEntryPointSuccess);
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    CHECK(direct == ptds);
#else
    CHECK(direct == legacy);
#endif
}

static void descriptors(CUcontext primary)
{
    const CUarray_format formats[] = {
        CU_AD_FORMAT_SIGNED_INT8, CU_AD_FORMAT_SIGNED_INT16, CU_AD_FORMAT_SIGNED_INT32,
        CU_AD_FORMAT_UNSIGNED_INT8, CU_AD_FORMAT_UNSIGNED_INT16, CU_AD_FORMAT_UNSIGNED_INT32,
        CU_AD_FORMAT_HALF, CU_AD_FORMAT_FLOAT
    };
    int bits[] = {8,16,32,8,16,32,16,32};
    for (int i = 0; i < 8; ++i) {
        for (unsigned n = 1; n <= 4; n *= 2) {
            CUDA_ARRAY_DESCRIPTOR d = {13, 7, formats[i], n}, got;
            CUarray a;
            DR(cuArrayCreate(&a, &d));
            DR(cuArrayGetDescriptor(&got, a));
            CHECK(got.Width == 13 && got.Height == 7 && got.Format == formats[i] && got.NumChannels == n);
            struct cudaChannelFormatDesc desc;
            struct cudaExtent extent;
            unsigned flags = 99;
            RT(cudaArrayGetInfo(&desc, &extent, &flags, (cudaArray_t)a));
            CHECK(extent.width == 13 && extent.height == 7 && !extent.depth && !flags);
            CHECK(desc.x == bits[i] && desc.y == (n >= 2 ? bits[i] : 0) &&
                  desc.z == (n == 4 ? bits[i] : 0) && desc.w == desc.z);
            CHECK(desc.f == (i < 3 ? cudaChannelFormatKindSigned :
                             i < 6 ? cudaChannelFormatKindUnsigned : cudaChannelFormatKindFloat));
            RT(cudaFreeArray((cudaArray_t)a));
            EXPECT(cuArrayGetDescriptor(&got, a), CUDA_ERROR_INVALID_HANDLE);
            cudaArray_t b;
            RT(cudaMallocArray(&b, &desc, 13, 7, 0));
            DR(cuArrayGetDescriptor(&got, (CUarray)b));
            CHECK(got.Format == formats[i] && got.NumChannels == n && (CUarray)b != a);
            DR(cuArrayDestroy((CUarray)b));
        }
    }
    CUarray a = NULL;
    CUDA_ARRAY3D_DESCRIPTOR d = {4, 0, 0, CU_AD_FORMAT_FLOAT, 3, 0};
    BAD(cuArray3DCreate(&a, &d));
    d.NumChannels = 4;
    d.Width = SIZE_MAX;
    BAD(cuArray3DCreate(&a, &d));
    d.Width = d.Height = UINT32_MAX;
    BAD(cuArray3DCreate(&a, &d));
    d.Height = 0;
    d.Width = 4;
    d.Depth = 2;
    BAD(cuArray3DCreate(&a, &d));
    d.Flags = CUDA_ARRAY3D_LAYERED;
    DR(cuArray3DCreate(&a, &d));
    CUDA_ARRAY3D_DESCRIPTOR volume;
    DR(cuArray3DGetDescriptor(&volume, a));
    CHECK(!volume.Height && volume.Depth == 2 && volume.Flags == CUDA_ARRAY3D_LAYERED);
    CUDA_ARRAY_DESCRIPTOR flat;
    BAD(cuArrayGetDescriptor(&flat, a));
    CUcontext other;
    DR(cuCtxCreate_v2(&other, 0, 0));
    EXPECT(cuArray3DGetDescriptor(&volume, a), CUDA_ERROR_INVALID_CONTEXT);
    EXPECT(cuArrayDestroy(a), CUDA_ERROR_INVALID_CONTEXT);
    CUarray transient;
    DR(cuArray3DCreate(&transient, &d));
    DR(cuCtxDestroy(other));
    DR(cuCtxSetCurrent(primary));
    EXPECT(cuArray3DGetDescriptor(&volume, transient), CUDA_ERROR_INVALID_HANDLE);
    DR(cuArrayDestroy(a));
    EXPECT(cuArrayDestroy(a), CUDA_ERROR_INVALID_HANDLE);
    d.Flags = CUDA_ARRAY3D_CUBEMAP;
    d.Height = 4;
    BAD(cuArray3DCreate(&a, &d));
    d.Depth = 6;
    DR(cuArray3DCreate(&a, &d));
    DR(cuArrayDestroy(a));
    d.Flags = CUDA_ARRAY3D_SPARSE | CUDA_ARRAY3D_DEFERRED_MAPPING;
    BAD(cuArray3DCreate(&a, &d));
    struct cudaChannelFormatDesc wrong = cudaCreateChannelDesc(8,16,0,0,cudaChannelFormatKindUnsigned);
    cudaArray_t invalid = NULL;
    EXPECT(cudaMallocArray(&invalid, &wrong, 8, 0, 0), cudaErrorInvalidChannelDescriptor);
    CHECK(!invalid && cudaGetLastError() == cudaErrorInvalidChannelDescriptor);
    RT(cudaFreeArray(NULL));
    puts("PASS 24 Driver/Runtime channel layouts, layered and cube shapes, context ownership and stale handles");
}

static void linear(CUfunction add, CUstream stream)
{
    enum { N = 257, bytes = N * sizeof(uint32_t) };
    uint32_t *input, *out;
    DR(cuMemAllocHost((void **)&input, bytes));
    DR(cuMemAllocHost((void **)&out, bytes + 8));
    for (unsigned i = 0; i < N; ++i)
        input[i] = 73 * i + 17;
    CUDA_ARRAY_DESCRIPTOR d = {N + 2, 0, CU_AD_FORMAT_UNSIGNED_INT32, 1};
    CUarray a, b;
    DR(cuArrayCreate(&a, &d));
    DR(cuArrayCreate(&b, &d));
    CUdeviceptr x, y, z;
    DR(cuMemAlloc(&x, bytes));
    DR(cuMemAlloc(&y, bytes));
    DR(cuMemAlloc(&z, bytes));
    memset(out, 0xa5, bytes + 8);
    DR(cuMemcpyHtoA(b, 0, out, bytes + 8));
    DR(cuMemcpyHtoAAsync(a, 4, input, bytes, stream));
    DR(cuStreamSynchronize(stream));
    DR(cuMemcpyAtoD(x, a, 4, bytes));
    DR(cuMemcpyAtoA(b, 4, a, 4, bytes));
    DR(cuMemcpyAtoD(y, b, 4, bytes));
    unsigned count = N;
    void *args[] = {&x,&y,&z,&count};
    DR(cuLaunchKernel(add, 5, 1, 1, 64, 1, 1, 0, stream, args, NULL));
    DR(cuStreamSynchronize(stream));
    DR(cuMemcpyDtoA(b, 4, z, bytes));
    memset(out, 0, bytes + 8);
    DR(cuMemcpyAtoHAsync(out, b, 0, bytes + 8, stream));
    DR(cuStreamSynchronize(stream));
    CHECK(out[0] == 0xa5a5a5a5 && out[N+1] == out[0]);
    for (unsigned i = 0; i < N; ++i)
        CHECK(out[i+1] == 2 * input[i]);
    BAD(cuMemcpyHtoA(a, 2, input, bytes));
    BAD(cuMemcpyAtoA(b, 4, a, 4, bytes - 1));
    BAD(cuMemcpyAtoA(a, 4, a, 8, bytes));
    BAD(cuMemcpyAtoH(out, b, 12, bytes));
    RT(cudaMemcpyToArray((cudaArray_t)a, 4, 0, input, bytes, cudaMemcpyDefault));
    RT(cudaMemcpyArrayToArray((cudaArray_t)b, 4, 0, (cudaArray_t)a, 4, 0, bytes, cudaMemcpyDeviceToDevice));
    RT(cudaMemcpyFromArray(out, (cudaArray_t)b, 4, 0, bytes, cudaMemcpyDeviceToHost));
    CHECK(!memcmp(input, out, bytes));
    input[0] += 7;
    input[N-1] += 11;
    RT(cudaMemcpyToArrayAsync((cudaArray_t)a, 4, 0, input, bytes, cudaMemcpyHostToDevice, stream));
    RT(cudaMemcpyFromArrayAsync(out, (cudaArray_t)a, 4, 0, bytes, cudaMemcpyDefault, stream));
    DR(cuStreamSynchronize(stream));
    CHECK(!memcmp(input, out, bytes));
    memset(out, 0, bytes);
    DR(cuMemcpyAtoH(out, a, 4, bytes));
    CHECK(!memcmp(input, out, bytes));
    DR(cuMemFree(x));
    DR(cuMemFree(y));
    DR(cuMemFree(z));
    DR(cuArrayDestroy(a));
    DR(cuArrayDestroy(b));
    DR(cuMemFreeHost(input));
    DR(cuMemFreeHost(out));
    puts("PASS array/device round trip, 257 RTX vector sums, byte offsets, overlap and both guards");
}

static void rectangles(CUstream stream)
{
    enum { W = 13, H = 7, E = 8, pitch = W * E + 11 };
    unsigned char input[pitch * H], output[pitch * H], expected[pitch * H];
    memset(expected, 0xa5, sizeof(expected));
    memset(output, 0xa5, sizeof(output));
    for (size_t i = 0; i < sizeof(input); ++i)
        input[i] = (unsigned char)(i * 107 + 3);
    struct cudaChannelFormatDesc format = cudaCreateChannelDesc(16,16,16,16,cudaChannelFormatKindFloat);
    cudaArray_t a, b;
    RT(cudaMallocArray(&a, &format, W, H, cudaArrayDefault));
    RT(cudaMallocArray(&b, &format, W, H, 0));
    RT(cudaMemcpy2DToArray(b, 0, 0, output, pitch, W*E, H, cudaMemcpyHostToDevice));
    RT(cudaMemcpy2DToArrayAsync(a, 2*E, 1, input + 1, pitch, 7*E, 4, cudaMemcpyDefault, stream));
    DR(cuStreamSynchronize(stream));
    RT(cudaMemcpy2DArrayToArray(b, 3*E, 2, a, 2*E, 1, 7*E, 4, cudaMemcpyDefault));
    for (int row = 0; row < 4; ++row)
        memcpy(expected + (row+2)*pitch + 3*E, input + row*pitch + 1, 7*E);
    EXPECT(cudaMemcpy2DToArray(b, 7*E, 0, input, pitch, 7*E, 4, cudaMemcpyDefault),
           cudaErrorInvalidValue);
    EXPECT(cudaMemcpy2DToArray(b, 0, 5, input, pitch, 7*E, 4, cudaMemcpyDefault),
           cudaErrorInvalidValue);
    EXPECT(cudaMemcpy2DToArray(b, 0, 0, input, pitch, E, 1, cudaMemcpyDeviceToHost),
           cudaErrorInvalidValue);
    RT(cudaMemcpy2DFromArrayAsync(output, pitch, b, 0, 0, W*E, H, cudaMemcpyDefault, stream));
    DR(cuStreamSynchronize(stream));
    CHECK(!memcmp(expected, output, sizeof(output)));
    CUDA_MEMCPY2D copy = {
        .srcMemoryType = CU_MEMORYTYPE_ARRAY, .srcArray = (CUarray)b,
        .dstMemoryType = CU_MEMORYTYPE_UNIFIED, .dstDevice = PTR(output),
        .dstPitch = pitch, .WidthInBytes = W*E, .Height = H
    };
    memset(output, 0xa5, sizeof(output));
    DR(cuMemcpy2DUnaligned(&copy));
    CHECK(!memcmp(expected, output, sizeof(output)));
    memset(output, 0xa5, sizeof(output));
    RT(cudaMemcpy2DFromArray(output, pitch, b, 0, 0, W*E, H, cudaMemcpyDefault));
    CHECK(!memcmp(expected, output, sizeof(output)));
    RT(cudaFreeArray(a));
    RT(cudaFreeArray(b));
    puts("PASS FP16x4 2D byte offsets, pitched copies, guarded rows and direction validation");
}

static void volumes(CUstream stream)
{
    enum { W = 5, H = 3, D = 2, P = 9, R = 6, count = P*R*D };
    uint32_t *input, *output;
    RT(cudaMallocHost((void **)&input, count * sizeof(*input)));
    RT(cudaMallocHost((void **)&output, count * sizeof(*output)));
    cudaArray_t a, b;
    struct cudaChannelFormatDesc format = cudaCreateChannelDesc(16,16,0,0,cudaChannelFormatKindUnsigned);
    struct cudaExtent extent = {11, 7, 4};
    RT(cudaMalloc3DArray(&a, &format, extent, 0));
    RT(cudaMalloc3DArray(&b, &format, extent, cudaArrayLayered));
    struct cudaChannelFormatDesc queried;
    RT(cudaGetChannelDesc(&queried, b));
    CHECK(queried.x == 16 && queried.y == 16 && !queried.z && !queried.w &&
          queried.f == cudaChannelFormatKindUnsigned);
    unsigned int flags = 0;
    RT(cudaArrayGetInfo(NULL, NULL, &flags, b));
    CHECK(flags == cudaArrayLayered);
    struct cudaMemcpy3DParms up = {
        .srcPtr = {input, P*4, P*4, R}, .srcPos = {4,1,0},
        .dstArray = a, .dstPos = {2,1,1},
        .extent = {W,H,D}, .kind = cudaMemcpyDefault
    };
    struct cudaMemcpy3DParms across = {
        .srcArray = a, .srcPos = {2,1,1}, .dstArray = b, .dstPos = {4,3,2},
        .extent = {W,H,D}, .kind = cudaMemcpyDeviceToDevice
    };
    struct cudaMemcpy3DParms down = {
        .srcArray = b, .srcPos = {4,3,2}, .dstPtr = {output,P*4,P*4,R},
        .dstPos = {8,2,0}, .extent = {W,H,D}, .kind = cudaMemcpyDefault
    };
    struct cudaMemcpy3DParms invalid = up;
    invalid.dstPos.z = 3;
    EXPECT(cudaMemcpy3D(&invalid), cudaErrorInvalidValue);
    invalid = up;
    invalid.extent.width = SIZE_MAX;
    EXPECT(cudaMemcpy3D(&invalid), cudaErrorInvalidValue);
    invalid = down;
    invalid.srcPos.x = 7;
    EXPECT(cudaMemcpy3D(&invalid), cudaErrorInvalidValue);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    RT(cudaMemcpy3DAsync(&up, stream));
    RT(cudaMemcpy3DAsync(&across, stream));
    RT(cudaMemcpy3DAsync(&down, stream));
    RT(cudaStreamEndCapture(stream, &graph));
    size_t number = 3;
    cudaGraphNode_t nodes[3];
    RT(cudaGraphGetNodes(graph, nodes, &number));
    CHECK(number == 3);
    int found = 0;
    for (size_t i = 0; i < number; ++i) {
        struct cudaMemcpy3DParms p;
        RT(cudaGraphMemcpyNodeGetParams(nodes[i], &p));
        CHECK(p.extent.width == W && p.extent.height == H && p.extent.depth == D);
        if (p.srcArray == a && p.dstArray == b) {
            CHECK(p.srcPos.x == 2 && p.dstPos.x == 4 && p.dstPos.z == 2 &&
                  !p.srcPtr.ptr && !p.dstPtr.ptr && p.kind == cudaMemcpyDeviceToDevice);
            CUDA_MEMCPY3D raw;
            DR(cuGraphMemcpyNodeGetParams(nodes[i], &raw));
            CHECK(raw.srcXInBytes == 8 && raw.dstXInBytes == 16 && raw.WidthInBytes == W*4);
            found++;
        }
    }
    CHECK(found == 1);
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    RT(cudaGraphDestroy(graph));
    for (unsigned run = 0; run < 3; ++run) {
        for (unsigned i = 0; i < count; ++i) {
            input[i] = 1207*i + 13*run + 7;
            output[i] = 0xfeca2100;
        }
        RT(cudaGraphLaunch(exec, stream));
        DR(cuStreamSynchronize(stream));
        for (int z = 0; z < D; ++z)
            for (int y = 0; y < R; ++y)
                for (int x = 0; x < P; ++x) {
                    int i = (z * R + y) * P + x;
                    int inside = x >= 2 && x < W+2 && y >= 2 && y < H+2;
                    CHECK(output[i] == (inside ? input[i-P-1] : 0xfeca2100));
                }
    }
    RT(cudaFreeArray(a));
    RT(cudaMalloc3DArray(&a, &format, extent, 0));
    memset(output, 0x47, count*4);
    CHECK(cudaGraphLaunch(exec, stream) != cudaSuccess);
    DR(cuStreamSynchronize(stream));
    for (int i = 0; i < count; ++i)
        CHECK(output[i] == 0x47474747);
    RT(cudaGraphExecDestroy(exec));
    RT(cudaFreeArray(a));
    RT(cudaFreeArray(b));
    RT(cudaFreeHost(input));
    RT(cudaFreeHost(output));
    puts("PASS 3D element/byte conversion, captured handles, layered replay, stale array rejection");
}

static void batch(CUstream stream)
{
    enum { width = 5, height = 3, depth = 2, pitch = 8, rows = 5,
           slot = pitch * rows * depth, count = 2 * slot };
    uint32_t input[count], output[count], expected[count];
    memset(expected, 0x5a, sizeof(expected));
    memset(output, 0x5a, sizeof(output));
    for (unsigned i = 0; i < count; ++i)
        input[i] = i * 173 + 31;
    const struct cudaChannelFormatDesc fmt =
        cudaCreateChannelDesc(8,8,8,8,cudaChannelFormatKindUnsigned);
    struct cudaExtent extent = {9,5,3};
    cudaArray_t a[2], b[2];
    CUDA_MEMCPY3D_BATCH_OP up[2] = {0}, across[2] = {0};
    struct cudaMemcpy3DBatchOp down[2] = {0};
    for (int i = 0; i < 2; ++i) {
        RT(cudaMalloc3DArray(&a[i], &fmt, extent, 0));
        RT(cudaMalloc3DArray(&b[i], &fmt, extent, cudaArrayLayered));
        up[i].src.type = CU_MEMCPY_OPERAND_TYPE_POINTER;
        up[i].src.op.ptr.ptr = PTR(input + i*slot + 1);
        up[i].src.op.ptr.rowLength = pitch;
        up[i].src.op.ptr.layerHeight = rows;
        up[i].dst.type = CU_MEMCPY_OPERAND_TYPE_ARRAY;
        up[i].dst.op.array.array = (CUarray)a[i];
        up[i].dst.op.array.offset = (CUoffset3D){2,1,1};
        up[i].extent = (CUextent3D){width,height,depth};
        up[i].srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL;
        across[i] = up[i];
        across[i].src = up[i].dst;
        across[i].dst.op.array.array = (CUarray)b[i];
        across[i].dst.op.array.offset = (CUoffset3D){1,2,0};
        across[i].srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
        down[i].src.type = cudaMemcpyOperandTypeArray;
        down[i].src.op.array.array = b[i];
        down[i].src.op.array.offset = (struct cudaOffset3D){1,2,0};
        down[i].dst.type = cudaMemcpyOperandTypePointer;
        down[i].dst.op.ptr.ptr = output + i*slot + 2;
        down[i].dst.op.ptr.rowLength = pitch;
        down[i].dst.op.ptr.layerHeight = rows;
        down[i].extent = (struct cudaExtent){width,height,depth};
        down[i].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        for (int z = 0; z < depth; ++z)
            for (int y = 0; y < height; ++y) {
                int base = i*slot + (z*rows + y)*pitch;
                memcpy(expected + base + 2, input + base + 1, width*4);
            }
    }
    size_t fail;
    DR(cuMemcpy3DBatchAsync(2, up, &fail, 0, stream));
    DR(cuMemcpy3DBatchAsync(2, across, &fail, 0, stream));
    down[1].src.op.array.offset.x = 5;
    EXPECT(cudaMemcpy3DBatchAsync(2, down, &fail, 0, stream), cudaErrorInvalidValue);
    CHECK(fail == 1);
    DR(cuStreamSynchronize(stream));
    for (size_t i = 0; i < count; ++i)
        CHECK(output[i] == 0x5a5a5a5a);
    down[1].src.op.array.offset.x = 1;
    RT(cudaMemcpy3DBatchAsync(2, down, &fail, 0, stream));
    DR(cuStreamSynchronize(stream));
    CHECK(!memcmp(expected, output, sizeof(output)));
    across[1].src.op.array.offset.x = SIZE_MAX;
    BAD(cuMemcpy3DBatchAsync(2, across, &fail, 0, stream));
    CHECK(fail == 1);
    for (int i = 0; i < 2; ++i) {
        RT(cudaFreeArray(a[i]));
        RT(cudaFreeArray(b[i]));
    }
    puts("PASS RGBA8 batched 3D pointer/array and array/array copies, pitch units, index 1 and atomic preflight");
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    DR(cuInit(0));
    CUcontext primary;
    DR(cuDevicePrimaryCtxRetain(&primary, 0));
    DR(cuCtxSetCurrent(primary));
    resolve("cuArrayCreate", 3020, (void *)cuArrayCreate, 0);
    resolve("cuArrayGetDescriptor", 3020, (void *)cuArrayGetDescriptor, 0);
    resolve("cuArray3DCreate", 3020, (void *)cuArray3DCreate, 0);
    resolve("cuArray3DGetDescriptor", 3020, (void *)cuArray3DGetDescriptor, 0);
    resolve("cuArrayDestroy", 2000, (void *)cuArrayDestroy, 0);
    resolve("cuMemcpyHtoA", 3020, (void *)cuMemcpyHtoA, 1);
    resolve("cuMemcpyAtoH", 3020, (void *)cuMemcpyAtoH, 1);
    resolve("cuMemcpyDtoA", 3020, (void *)cuMemcpyDtoA, 1);
    resolve("cuMemcpyAtoD", 3020, (void *)cuMemcpyAtoD, 1);
    resolve("cuMemcpyAtoA", 3020, (void *)cuMemcpyAtoA, 1);
    resolve("cuMemcpyAtoHAsync", 3020, (void *)cuMemcpyAtoHAsync, 1);
    resolve("cuMemcpyHtoAAsync", 3020, (void *)cuMemcpyHtoAAsync, 1);
    descriptors(primary);
    CUstream stream;
    CUmodule module;
    CUfunction add;
    DR(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    DR(cuModuleLoad(&module, argv[1]));
    DR(cuModuleGetFunction(&add, module, "vector_add"));
    linear(add, stream);
    rectangles(stream);
    volumes(stream);
    batch(stream);
    DR(cuModuleUnload(module));
    DR(cuStreamDestroy(stream));
    DR(cuCtxSetCurrent(NULL));
    DR(cuDevicePrimaryCtxRelease(0));
    return 0;
}
