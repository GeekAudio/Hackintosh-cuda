#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do { if (!(call)) { \
    fprintf(stderr, "pointer_attributes line %d: %s\n", __LINE__, #call); \
    exit(1); \
} } while (0)
#define DR(call) CHECK((call) == CUDA_SUCCESS)
#define RT(call) CHECK((call) == cudaSuccess)
#define PTR(x) ((CUdeviceptr)(uintptr_t)(x))
#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

_Static_assert(sizeof(struct cudaPointerAttributes) == 24, "CUDA 12.9 x86_64");
_Static_assert(CU_POINTER_ATTRIBUTE_BUFFER_ID == 7 &&
               CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE == 17 &&
               CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE == 21, "attribute ABI");

static void check_entry(const char *name, int version, void *function)
{
    CUdriverProcAddressQueryResult status;
    enum cudaDriverEntryPointQueryResult rt_status;
    void *p = NULL;
    DR(cuGetProcAddress_v2(name, &p, version - 1, 0, &status));
    CHECK(!p && status == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    DR(cuGetProcAddress_v2(name, &p, version, 0, &status));
    CHECK(p == function && status == CU_GET_PROC_ADDRESS_SUCCESS);
    p = NULL;
    RT(cudaGetDriverEntryPointByVersion(name, &p, version, 0, &rt_status));
    CHECK(p == function && rt_status == cudaDriverEntryPointSuccess);
}

static void check_context(CUcontext primary)
{
    CUcontext other;
    unsigned int v = 0;
    DR(cuCtxGetApiVersion(NULL, &v));
    CHECK(v == 3020);
    DR(cuCtxCreate_v2(&other, 0, 0));
    DR(cuCtxGetApiVersion(primary, &v));
    CHECK(v == 3020);
    CUcontext popped;
    DR(cuCtxPopCurrent(&popped));
    CHECK(popped == other);
    DR(cuCtxPopCurrent(&popped));
    CHECK(popped == primary);
    CHECK(cuCtxGetApiVersion(NULL, &v) == CUDA_ERROR_INVALID_CONTEXT);
    DR(cuCtxGetApiVersion(other, &v));
    CHECK(v == 3020);
    CHECK(cuCtxGetApiVersion(other, NULL) == CUDA_ERROR_INVALID_VALUE);
    DR(cuCtxDestroy(other));
    v = 0xfeed;
    CHECK(cuCtxGetApiVersion(other, &v) == CUDA_ERROR_INVALID_CONTEXT && v == 0xfeed);
    DR(cuCtxSetCurrent(primary));
    puts("PASS context ABI for current, non-current, missing and destroyed contexts");
}

static void check_non_cuda(CUdeviceptr ptr)
{
    unsigned int type = 42;
    CUdeviceptr alias = ptr + 1;
    CUcontext context = (CUcontext)(uintptr_t)1;
    void *host = &type;
    unsigned long long id = 42;
    size_t size = 42;
    CUpointer_attribute attrs[] = {CU_POINTER_ATTRIBUTE_CONTEXT,
        CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_DEVICE_POINTER,
        CU_POINTER_ATTRIBUTE_HOST_POINTER, CU_POINTER_ATTRIBUTE_BUFFER_ID,
        CU_POINTER_ATTRIBUTE_RANGE_SIZE};
    void *out[] = {&context, &type, &alias, &host, &id, &size};
    CHECK(cuPointerGetAttribute(&type, attrs[1], ptr) == CUDA_ERROR_INVALID_VALUE);
    CHECK(type == 42);
    DR(cuPointerGetAttributes(COUNT(attrs), attrs, out, ptr));
    CHECK(!context && !type && !alias && !host && !id && !size);
}

static void check_device(CUcontext primary)
{
    CUdeviceptr p, alias, base;
    DR(cuMemAlloc(&p, 257));
    CUcontext owner;
    void *host = &owner;
    size_t size;
    unsigned long long id, again;
    CUmemoryPool pool = (CUmemoryPool)(uintptr_t)1;
    int ordinal = -1;
    unsigned int mapped = 0;
    struct { unsigned int type, guard; } field = {0, 0xbeef};
    CUpointer_attribute attrs[] = {CU_POINTER_ATTRIBUTE_CONTEXT,
        CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_DEVICE_POINTER,
        CU_POINTER_ATTRIBUTE_HOST_POINTER, CU_POINTER_ATTRIBUTE_BUFFER_ID,
        CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE,
        CU_POINTER_ATTRIBUTE_MAPPED, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
        CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE};
    void *out[] = {&owner, &field.type, &alias, &host, &id, &base, &size,
                   &mapped, &ordinal, &pool};
    DR(cuPointerGetAttributes(COUNT(attrs), attrs, out, p + 256));
    CHECK(owner == primary && field.type == CU_MEMORYTYPE_DEVICE && field.guard == 0xbeef);
    CHECK(alias == p + 256 && !host && id && base == p && size == 257 &&
          mapped == 1 && ordinal == 0 && !pool);
    DR(cuPointerGetAttribute(&again, CU_POINTER_ATTRIBUTE_BUFFER_ID, p));
    CHECK(id == again);
    CHECK(cuPointerGetAttribute(&host, CU_POINTER_ATTRIBUTE_HOST_POINTER, p) ==
          CUDA_ERROR_INVALID_VALUE);
    struct cudaPointerAttributes runtime;
    RT(cudaPointerGetAttributes(&runtime, (void *)(uintptr_t)(p + 7)));
    CHECK(runtime.type == cudaMemoryTypeDevice && runtime.device == 0 &&
          PTR(runtime.devicePointer) == p + 7 && !runtime.hostPointer);
    CUpointer_attribute capabilities[] = {CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
        CU_POINTER_ATTRIBUTE_IS_MANAGED, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE,
        CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES, CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE,
        CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE};
    for (size_t i = 0; i < COUNT(capabilities); ++i) {
        field.type = 42;
        DR(cuPointerGetAttribute(&field.type, capabilities[i], p));
        CHECK(!field.type && field.guard == 0xbeef);
    }
    owner = NULL;
    out[1] = NULL;
    CHECK(cuPointerGetAttributes(2, attrs, out, p) == CUDA_ERROR_INVALID_VALUE && !owner);
    out[1] = &field.type;
    attrs[1] = CU_POINTER_ATTRIBUTE_P2P_TOKENS;
    CHECK(cuPointerGetAttributes(2, attrs, out, p) == CUDA_ERROR_NOT_SUPPORTED && !owner);
    CHECK(cuPointerGetAttributes(0, attrs, out, p) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuPointerGetAttributes(1, NULL, out, p) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuPointerGetAttributes(1, attrs, NULL, p) == CUDA_ERROR_INVALID_VALUE);
    CUpointer_attribute repeated[40];
    void *dest[40];
    unsigned long long ids[40] = {0};
    for (size_t i = 0; i < COUNT(ids); ++i) {
        repeated[i] = CU_POINTER_ATTRIBUTE_BUFFER_ID;
        dest[i] = &ids[i];
    }
    DR(cuPointerGetAttributes(COUNT(ids), repeated, dest, p));
    for (size_t i = 0; i < COUNT(ids); ++i)
        CHECK(ids[i] == id);
    check_non_cuda(p + 257);
    DR(cuMemFree(p));
    check_non_cuda(p);
    puts("PASS device range, identities, output widths, batched defaults and all-or-nothing validation");
}

static void check_host(void)
{
    uint32_t pageable[4] = {1, 2, 3, 4};
    struct cudaPointerAttributes info;
    check_non_cuda(PTR(pageable));
    RT(cudaPointerGetAttributes(&info, pageable));
    CHECK(info.type == cudaMemoryTypeUnregistered && info.hostPointer == pageable &&
          !info.devicePointer);
    DR(cuMemHostRegister(pageable, sizeof(pageable), 0));
    RT(cudaPointerGetAttributes(&info, pageable + 1));
    CHECK(info.type == cudaMemoryTypeHost && info.hostPointer == pageable + 1 &&
          !info.devicePointer);
    CUdeviceptr gpu;
    CHECK(cuPointerGetAttribute(&gpu, CU_POINTER_ATTRIBUTE_DEVICE_POINTER, PTR(pageable)) ==
          CUDA_ERROR_INVALID_VALUE);
    DR(cuMemHostUnregister(pageable));
    check_non_cuda(PTR(pageable));

    uint32_t *host = NULL;
    RT(cudaMallocHost((void **)&host, 6 * sizeof(*host)));
    host[0] = host[5] = 0xfeedface;
    DR(cuMemHostGetDevicePointer(&gpu, host + 1, 0));
    unsigned long long host_id, device_id;
    DR(cuPointerGetAttribute(&host_id, CU_POINTER_ATTRIBUTE_BUFFER_ID, PTR(host)));
    DR(cuPointerGetAttribute(&device_id, CU_POINTER_ATTRIBUTE_BUFFER_ID, gpu));
    CHECK(host_id && host_id == device_id);
    for (int i = 0; i < 2; ++i) {
        const void *ptr = i ? (void *)(uintptr_t)gpu : host + 1;
        RT(cudaPointerGetAttributes(&info, ptr));
        CHECK(info.type == cudaMemoryTypeHost && info.hostPointer == host + 1 &&
              PTR(info.devicePointer) == gpu && info.device == 0);
    }
    RT(cudaMemcpy(info.devicePointer, pageable, sizeof(pageable), cudaMemcpyDefault));
    RT(cudaDeviceSynchronize());
    CHECK(!memcmp(host + 1, pageable, sizeof(pageable)));
    CHECK(host[0] == 0xfeedface && host[5] == 0xfeedface);
    RT(cudaFreeHost(host));
    check_non_cuda(gpu);
    puts("PASS pageable, registered and mapped host pointers, disjoint aliases and guarded default copy");
}

static void check_pool(void)
{
    CUstream stream;
    CUmemoryPool pool, found;
    CUdeviceptr first, second;
    unsigned long long id1, id2, backing1, backing2;
    DR(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    DR(cuDeviceGetDefaultMemPool(&pool, 0));
    unsigned long long threshold = 1 << 20;
    DR(cuMemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold));
    DR(cuMemAllocAsync(&first, 4096, stream));
    DR(cuPointerGetAttribute(&found, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, first + 1));
    CHECK(found == pool);
    DR(cuPointerGetAttribute(&id1, CU_POINTER_ATTRIBUTE_BUFFER_ID, first));
    unsigned int flag = 1;
    DR(cuPointerSetAttribute(&flag, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, first + 1));
    DR(cuPointerGetAttribute(&backing1, CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID, first));
    DR(cuMemFreeAsync(first, stream));
    check_non_cuda(first);
    DR(cuMemAllocAsync(&second, 2048, stream));
    DR(cuPointerGetAttribute(&id2, CU_POINTER_ATTRIBUTE_BUFFER_ID, second));
    DR(cuPointerGetAttribute(&flag, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, second));
    CHECK(flag == 0);
    DR(cuPointerGetAttribute(&backing2, CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID, second));
    CHECK(first == second && id1 && id2 && id1 != id2 && backing1 == backing2);
    DR(cuMemFreeAsync(second, stream));
    DR(cuStreamSynchronize(stream));
    DR(cuMemPoolTrimTo(pool, 0));
    DR(cuStreamDestroy(stream));
    puts("PASS stream-ordered pool reuse, fresh allocation ID and stable backing block ID");
}

static void check_sync_memops(void)
{
    const CUpointer_attribute sync = CU_POINTER_ATTRIBUTE_SYNC_MEMOPS;
    CUdriverProcAddressQueryResult status;
    void *htod, *dtod;
    DR(cuGetProcAddress_v2("cuMemcpyHtoD", &htod, 12090,
                            CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &status));
    CHECK(htod && status == CU_GET_PROC_ADDRESS_SUCCESS);
    DR(cuGetProcAddress_v2("cuMemcpyDtoD", &dtod, 12090,
                            CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &status));
    CHECK(dtod && status == CU_GET_PROC_ADDRESS_SUCCESS);
    typedef CUresult (*Upload)(CUdeviceptr, const void *, size_t);
    typedef CUresult (*Copy)(CUdeviceptr, CUdeviceptr, size_t);
    const size_t size = 1u << 20;
    unsigned char *input = malloc(size), *result = malloc(size);
    CHECK(input && result);
    for (size_t i = 0; i < size; ++i)
        input[i] = (unsigned char)(i * 27 + i / 127);
    CUdeviceptr a, b;
    DR(cuMemAlloc(&a, size));
    DR(cuMemAlloc(&b, size));
    unsigned int on = 1, off = 0, bad = 2, flag = 42;
    CHECK(cuPointerSetAttribute(NULL, sync, a) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuPointerSetAttribute(&bad, sync, a) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuPointerSetAttribute(&on, sync, PTR(input)) == CUDA_ERROR_INVALID_VALUE);
    CHECK(cuPointerSetAttribute(&on, CU_POINTER_ATTRIBUTE_IS_MANAGED, a) ==
          CUDA_ERROR_INVALID_VALUE);
    DR(cuPointerGetAttribute(&flag, sync, a));
    CHECK(flag == 0);
    DR(((Upload)htod)(a, input, size));
    DR(cuPointerSetAttribute(&on, sync, a + 3));
    DR(cuStreamQuery(CU_STREAM_PER_THREAD));
    DR(cuPointerGetAttribute(&flag, sync, a));
    CHECK(flag == 1);
    DR(((Upload)htod)(a, input, size));
    DR(cuStreamQuery(CU_STREAM_PER_THREAD));
    DR(((Copy)dtod)(b, a, size));
    DR(cuStreamQuery(CU_STREAM_PER_THREAD));
    DR(cuPointerSetAttribute(&off, sync, a));
    DR(((Copy)dtod)(b, a, size));
    DR(cuPointerSetAttribute(&on, sync, b));
    DR(cuStreamQuery(CU_STREAM_PER_THREAD));
    DR(((Copy)dtod)(b, a, size));
    DR(cuStreamQuery(CU_STREAM_PER_THREAD));
    DR(cuMemcpyDtoH(result, b, size));
    CHECK(!memcmp(input, result, size));
    DR(cuPointerSetAttribute(&off, sync, b));
    unsigned int flags;
    DR(cuCtxGetFlags(&flags));
    DR(cuCtxSetFlags(flags | CU_CTX_SYNC_MEMOPS));
    DR(((Upload)htod)(a, input, size));
    DR(cuStreamQuery(CU_STREAM_PER_THREAD));
    DR(((Copy)dtod)(b, a, size));
    DR(cuStreamQuery(CU_STREAM_PER_THREAD));
    DR(cuCtxSetFlags(flags));
    DR(cuMemFree(a));
    DR(cuMemFree(b));
    free(input);
    free(result);
    puts("PASS per-allocation and context SYNC_MEMOPS, PTDS upload and DtoD, 1 MiB exact");
}

int main(void)
{
    unsigned int version;
    CHECK(cuCtxGetApiVersion(NULL, &version) == CUDA_ERROR_NOT_INITIALIZED);
    DR(cuInit(0));
    CUcontext primary;
    DR(cuDevicePrimaryCtxRetain(&primary, 0));
    DR(cuCtxSetCurrent(primary));
    check_entry("cuCtxGetApiVersion", 3020, (void *)cuCtxGetApiVersion);
    check_entry("cuPointerGetAttributes", 7000, (void *)cuPointerGetAttributes);
    check_entry("cuPointerSetAttribute", 6000, (void *)cuPointerSetAttribute);
    check_context(primary);
    check_non_cuda(0);
    check_device(primary);
    check_sync_memops();
    check_host();
    check_pool();
    DR(cuCtxSetCurrent(NULL));
    DR(cuDevicePrimaryCtxRelease(0));
    return 0;
}
