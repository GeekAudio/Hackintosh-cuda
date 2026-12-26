#include "include/cuda_runtime_api.h"
#include <stdio.h>
#include <stdlib.h>
#include "include/cuda_profiler_api.h"

#include "cuda_subset.h"
#include "runtime_internal.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_map.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static _Thread_local cudaError_t g_last_error = cudaSuccess;
static _Thread_local int g_current_device = 0;

static bool runtime_device_flags_valid(unsigned int flags)
{
    const unsigned int supported = cudaDeviceScheduleMask |
                                  cudaDeviceLmemResizeToMax |
                                  cudaDeviceSyncMemops;
    const unsigned int schedule = flags & cudaDeviceScheduleMask;
    if ((flags & ~supported) != 0)
        return false;
    return schedule == cudaDeviceScheduleAuto ||
           schedule == cudaDeviceScheduleSpin ||
           schedule == cudaDeviceScheduleYield ||
           schedule == cudaDeviceScheduleBlockingSync;
}

static cudaError_t remember_error(cudaError_t error)
{
    if (error != cudaSuccess)
        g_last_error = error;
    return error;
}

cudaError_t nvkCudaRuntimeSetLastError(cudaError_t error)
{
    if (error != cudaSuccess)
        g_last_error = error;
    return error;
}

static cudaError_t from_driver(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS:
        return cudaSuccess;
    case CUDA_ERROR_INVALID_VALUE:
        return cudaErrorInvalidValue;
    case CUDA_ERROR_OUT_OF_MEMORY:
        return cudaErrorMemoryAllocation;
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED:
        return cudaErrorInitializationError;
    case CUDA_ERROR_NO_DEVICE:
        return cudaErrorNoDevice;
    case CUDA_ERROR_INVALID_DEVICE:
        return cudaErrorInvalidDevice;
    case CUDA_ERROR_INVALID_IMAGE:
        return cudaErrorInvalidKernelImage;
    case CUDA_ERROR_NO_BINARY_FOR_GPU:
        return cudaErrorNoKernelImageForDevice;
    case CUDA_ERROR_INVALID_PTX:
        return cudaErrorInvalidPtx;
    case CUDA_ERROR_JIT_COMPILER_NOT_FOUND:
        return cudaErrorJitCompilerNotFound;
    case CUDA_ERROR_UNSUPPORTED_PTX_VERSION:
        return cudaErrorUnsupportedPtxVersion;
    case CUDA_ERROR_FILE_NOT_FOUND:
        return cudaErrorFileNotFound;
    case CUDA_ERROR_OPERATING_SYSTEM:
        return cudaErrorOperatingSystem;
    case CUDA_ERROR_INVALID_CONTEXT:
        return cudaErrorDeviceUninitialized;
    case CUDA_ERROR_CONTEXT_IS_DESTROYED:
        return cudaErrorContextIsDestroyed;
    case CUDA_ERROR_INVALID_HANDLE:
        return cudaErrorInvalidResourceHandle;
    case CUDA_ERROR_ARRAY_IS_MAPPED: return cudaErrorArrayIsMapped;
    case CUDA_ERROR_ALREADY_MAPPED: return cudaErrorAlreadyMapped;
    case CUDA_ERROR_NOT_MAPPED: return cudaErrorNotMapped;
    case CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED:
        return cudaErrorHostMemoryAlreadyRegistered;
    case CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED:
        return cudaErrorHostMemoryNotRegistered;
    case CUDA_ERROR_NOT_READY:
        return cudaErrorNotReady;
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
        return cudaErrorLaunchOutOfResources;
    case CUDA_ERROR_NOT_PERMITTED:
        return cudaErrorNotPermitted;
    case CUDA_ERROR_NOT_SUPPORTED:
        return cudaErrorNotSupported;
    case CUDA_ERROR_ILLEGAL_STATE:
        return cudaErrorIllegalState;
    case CUDA_ERROR_LOSSY_QUERY:
        return cudaErrorLossyQuery;
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED:
        return cudaErrorStreamCaptureUnsupported;
    case CUDA_ERROR_STREAM_CAPTURE_INVALIDATED:
        return cudaErrorStreamCaptureInvalidated;
    case CUDA_ERROR_STREAM_CAPTURE_MERGE:
        return cudaErrorStreamCaptureMerge;
    case CUDA_ERROR_STREAM_CAPTURE_UNMATCHED:
        return cudaErrorStreamCaptureUnmatched;
    case CUDA_ERROR_STREAM_CAPTURE_UNJOINED:
        return cudaErrorStreamCaptureUnjoined;
    case CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD:
        return cudaErrorStreamCaptureWrongThread;
    case CUDA_ERROR_STREAM_CAPTURE_ISOLATION:
        return cudaErrorStreamCaptureIsolation;
    case CUDA_ERROR_STREAM_CAPTURE_IMPLICIT:
        return cudaErrorStreamCaptureImplicit;
    case CUDA_ERROR_CAPTURED_EVENT:
        return cudaErrorCapturedEvent;
    case CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE:
        return cudaErrorGraphExecUpdateFailure;
    default:
        return cudaErrorUnknown;
    }
}

cudaError_t nvkCudaRuntimeFromDriver(CUresult result)
{
    return from_driver(result);
}

static cudaError_t query_function_attributes(CUfunction function, void *destination)
{
    int values[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES + 1] = {0};
    for (int attr = CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK;
         attr <= CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES; ++attr) {
        CUresult result = cuFuncGetAttribute(&values[attr], (CUfunction_attribute)attr,
                                             function);
        /* External cubins can omit the assembler command line. This Runtime
         * field has no unknown value. In that case it retains the SDK
         * default; the individual Driver query reports NOT_SUPPORTED. */
        if (attr == CU_FUNC_ATTRIBUTE_CACHE_MODE_CA && result == CUDA_ERROR_NOT_SUPPORTED)
            continue;
        /* Kernels built by LLVM can lack the version records the Driver
         * query reads. CUB asks cudaFuncGetAttributes for ptxVersion to pick
         * its tuning, and the whole call failed (llama.cpp's large ARGSORT).
         * The device's compute capability is the version such a kernel was
         * built for here. */
        /* The constant-bank size is informational in cudaFuncAttributes;
         * when the image does not record it, report none rather than fail
         * the query CUB depends on. */
        if (attr == CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES && result == CUDA_ERROR_NOT_SUPPORTED) {
            values[attr] = 0;
            continue;
        }
        /* Some cubins have call relocations whose stack size the Driver
         * cannot resolve. Leave this informational field at zero so callers
         * can still query the kernel's launch limits. */
        if (attr == CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES && result == CUDA_ERROR_NOT_SUPPORTED) {
            values[attr] = 0;
            continue;
        }
        if ((attr == CU_FUNC_ATTRIBUTE_PTX_VERSION || attr == CU_FUNC_ATTRIBUTE_BINARY_VERSION) &&
            result == CUDA_ERROR_NOT_SUPPORTED) {
            int major = 0, minor = 0;
            if (cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 0) ==
                    CUDA_SUCCESS &&
                cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0) ==
                    CUDA_SUCCESS) {
                values[attr] = major * 10 + minor;
                continue;
            }
        }
        if (result != CUDA_SUCCESS) {
            if (getenv("NVK_CUDA_TRACE"))
                fprintf(stderr, "nvk-cuda: cudaFuncGetAttributes: attribute %d failed (%d)\n",
                        attr, (int)result);
            return from_driver(result);
        }
    }

    /* GA102 has no thread-block cluster configuration. The unconfigured
     * carveout hint is cudaSharedmemCarveoutDefault (-1). */
    struct cudaFuncAttributes attributes = {
        .sharedSizeBytes = (size_t)values[CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES],
        .constSizeBytes = (size_t)values[CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES],
        .localSizeBytes = (size_t)values[CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES],
        .maxThreadsPerBlock = values[CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK],
        .numRegs = values[CU_FUNC_ATTRIBUTE_NUM_REGS],
        .ptxVersion = values[CU_FUNC_ATTRIBUTE_PTX_VERSION],
        .binaryVersion = values[CU_FUNC_ATTRIBUTE_BINARY_VERSION],
        .cacheModeCA = values[CU_FUNC_ATTRIBUTE_CACHE_MODE_CA],
        .maxDynamicSharedSizeBytes = values[CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES],
        .preferredShmemCarveout = -1
    };
    *(struct cudaFuncAttributes *)destination = attributes;
    return cudaSuccess;
}

static cudaError_t set_max_dynamic_shared(CUfunction function, void *value)
{
    return from_driver(cuFuncSetAttribute(function,
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, *(const int *)value));
}

cudaError_t CUDARTAPI cudaFuncSetAttribute(const void *function,
                                          enum cudaFuncAttribute attribute, int value)
{
    if (attribute != cudaFuncAttributeMaxDynamicSharedMemorySize) {
        cudaError_t error = (int)attribute >= 9 && (int)attribute <= 15
            ? cudaErrorNotSupported : cudaErrorInvalidValue;
        return nvkCudaRuntimeSetLastError(error);
    }
    return nvkCudaRuntimeSetLastError(
        nvkCudaRuntimeWithFunction(function, set_max_dynamic_shared, &value));
}

cudaError_t CUDARTAPI cudaFuncGetAttributes(struct cudaFuncAttributes *attributes,
                                           const void *function)
{
    if (!attributes || !function)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    return nvkCudaRuntimeSetLastError(
        nvkCudaRuntimeWithFunction(function, query_function_attributes, attributes));
}

static cudaError_t from_device_pointer_result(CUresult result)
{
    if (result == CUDA_ERROR_INVALID_VALUE)
        return cudaErrorInvalidDevicePointer;
    return from_driver(result);
}

cudaError_t nvkRuntimeClassifyCopyPointer(const void *pointer,
                                          RuntimeCopyPointerInfo *info)
{
    unsigned int memory_type = 0;
    CUdeviceptr range_start = 0;
    size_t range_size = 0;
    CUdeviceptr device_pointer = (CUdeviceptr)(uintptr_t)pointer;
    CUresult result;

    if (!pointer || !info)
        return cudaErrorInvalidValue;

    CUpointer_attribute attrs[] = {
        CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
        CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE,
    };
    void *out[] = {&memory_type, &range_start, &range_size};
    result = cuPointerGetAttributes(3, attrs, out, device_pointer);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    if (!memory_type) {
        info->type = RUNTIME_COPY_HOST_PAGEABLE;
        info->range_start = 0;
        info->range_size = 0;
        return cudaSuccess;
    }
    if (memory_type == CU_MEMORYTYPE_DEVICE) {
        info->type = RUNTIME_COPY_DEVICE;
        info->range_start = 0;
        info->range_size = 0;
        return cudaSuccess;
    }
    if (memory_type != CU_MEMORYTYPE_HOST)
        return cudaErrorInvalidValue;

    uintptr_t address = (uintptr_t)pointer;
    if (range_start > UINTPTR_MAX || range_size == 0 ||
        address < (uintptr_t)range_start ||
        address - (uintptr_t)range_start >= range_size)
        return cudaErrorInvalidValue;

    info->type = RUNTIME_COPY_HOST_PINNED;
    info->range_start = (uintptr_t)range_start;
    info->range_size = range_size;
    return cudaSuccess;
}

cudaError_t nvkRuntimeValidateHostVMRange(const void *pointer,
                                          size_t bytes,
                                          bool destination,
                                          bool require_pageable)
{
    uintptr_t begin = (uintptr_t)pointer;
    if (!pointer || bytes == 0 || bytes > UINTPTR_MAX - begin)
        return cudaErrorInvalidValue;

    vm_prot_t required_protection = destination ? VM_PROT_WRITE : VM_PROT_READ;
    uintptr_t end = begin + bytes;
    uintptr_t cursor = begin;
    while (cursor < end) {
        mach_vm_address_t region_address = (mach_vm_address_t)cursor;
        mach_vm_size_t region_size = 0;
        vm_region_basic_info_data_64_t information = {0};
        mach_msg_type_number_t information_count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object_name = MACH_PORT_NULL;
        kern_return_t status = mach_vm_region(
            mach_task_self(), &region_address, &region_size,
            VM_REGION_BASIC_INFO_64, (vm_region_info_t)&information,
            &information_count, &object_name);
        if (object_name != MACH_PORT_NULL)
            (void)mach_port_deallocate(mach_task_self(), object_name);

        if (status != KERN_SUCCESS || region_address > cursor ||
            region_size == 0 ||
            (information.protection & required_protection) !=
                required_protection ||
            region_size > UINTPTR_MAX - (uintptr_t)region_address)
            return cudaErrorInvalidValue;

        uintptr_t region_end = (uintptr_t)region_address + region_size;
        if (cursor >= region_end)
            return cudaErrorInvalidValue;

        if (require_pageable) {
            unsigned int memory_type = 0;
            CUresult result = cuPointerGetAttribute(
                &memory_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                (CUdeviceptr)cursor);
            if (result == CUDA_SUCCESS)
                return cudaErrorInvalidValue;
            if (result != CUDA_ERROR_INVALID_VALUE)
                return from_driver(result);
        }

        cursor = region_end < end ? region_end : end;
    }
    return cudaSuccess;
}

cudaError_t nvkRuntimeValidateHostCopyEndpoint(
    const void *pointer, size_t bytes, bool destination,
    const RuntimeCopyPointerInfo *info, bool require_pageable)
{
    if (!pointer || !info || info->type == RUNTIME_COPY_DEVICE)
        return cudaErrorInvalidValue;

    if (info->type == RUNTIME_COPY_HOST_PINNED) {
        uintptr_t address = (uintptr_t)pointer;
        if (address < info->range_start ||
            address - info->range_start > info->range_size ||
            bytes > info->range_size - (address - info->range_start))
            return cudaErrorInvalidValue;
    }

    return nvkRuntimeValidateHostVMRange(pointer, bytes, destination,
                                         require_pageable);
}

bool nvkRuntimeCopyPointerIsDevice(const RuntimeCopyPointerInfo *info)
{
    return info && info->type == RUNTIME_COPY_DEVICE;
}

cudaError_t nvkRuntimeResolveCopyKind(const RuntimeCopyPointerInfo *destination,
                                      const RuntimeCopyPointerInfo *source,
                                      cudaMemcpyKind *kind)
{
    if (!destination || !source || !kind)
        return cudaErrorInvalidValue;

    if (*kind == cudaMemcpyDefault) {
        if (nvkRuntimeCopyPointerIsDevice(destination))
            *kind = nvkRuntimeCopyPointerIsDevice(source)
                        ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        else
            *kind = nvkRuntimeCopyPointerIsDevice(source)
                        ? cudaMemcpyDeviceToHost : cudaMemcpyHostToHost;
    }

    bool valid = false;
    switch (*kind) {
    case cudaMemcpyHostToHost:
        valid = !nvkRuntimeCopyPointerIsDevice(destination) &&
                !nvkRuntimeCopyPointerIsDevice(source);
        break;
    case cudaMemcpyHostToDevice:
        valid = nvkRuntimeCopyPointerIsDevice(destination) &&
                !nvkRuntimeCopyPointerIsDevice(source);
        break;
    case cudaMemcpyDeviceToHost:
        valid = !nvkRuntimeCopyPointerIsDevice(destination) &&
                nvkRuntimeCopyPointerIsDevice(source);
        break;
    case cudaMemcpyDeviceToDevice:
        valid = nvkRuntimeCopyPointerIsDevice(destination) &&
                nvkRuntimeCopyPointerIsDevice(source);
        break;
    default:
        return cudaErrorInvalidMemcpyDirection;
    }
    return valid ? cudaSuccess : cudaErrorInvalidValue;
}

static cudaError_t validate_memcpy_host_endpoints(
    void *destination,
    const void *source,
    size_t bytes,
    cudaMemcpyKind kind,
    const RuntimeCopyPointerInfo *destination_info,
    const RuntimeCopyPointerInfo *source_info)
{
    cudaError_t error;
    if (kind == cudaMemcpyHostToHost || kind == cudaMemcpyDeviceToHost) {
        error = nvkRuntimeValidateHostCopyEndpoint(
            destination, bytes, true, destination_info, false);
        if (error != cudaSuccess)
            return error;
    }
    if (kind == cudaMemcpyHostToHost || kind == cudaMemcpyHostToDevice) {
        error = nvkRuntimeValidateHostCopyEndpoint(
            source, bytes, false, source_info, false);
        if (error != cudaSuccess)
            return error;
    }
    return cudaSuccess;
}

static cudaError_t initialize_runtime(void)
{
    return from_driver(cuInit(0));
}

cudaError_t CUDARTAPI cudaRuntimeGetVersion(int *version)
{
    if (!version)
        return remember_error(cudaErrorInvalidValue);
    *version = 12090; /* Runtime ABI selected at build time, independent of the loaded ICD. */
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDriverGetVersion(int *version)
{
    if (!version)
        return remember_error(cudaErrorInvalidValue);
    CUresult result = cuDriverGetVersion(version);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    return cudaSuccess;
}

static cudaError_t retain_primary_context(int ordinal, CUcontext *primary)
{
    CUdevice device = 0;
    CUresult result = cuDeviceGet(&device, ordinal);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    return remember_error(from_driver(nvkCuRuntimeRetainPrimary(primary, device)));
}

static cudaError_t bind_primary_context(int ordinal)
{
    CUcontext primary = NULL;
    cudaError_t error = retain_primary_context(ordinal, &primary);
    if (error != cudaSuccess)
        return error;

    /* The Driver keeps the Runtime's retain if setting the current context
     * fails, so a caller can retry binding without acquiring another ref. */
    return remember_error(from_driver(cuCtxSetCurrent(primary)));
}

cudaError_t cuda_runtime_ensure_context(void)
{
    cudaError_t error = initialize_runtime();
    if (error != cudaSuccess)
        return remember_error(error);

    CUcontext current = NULL;
    CUresult result = cuCtxGetCurrent(&current);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    if (!current)
        return bind_primary_context(g_current_device);

    /* GetCurrent deliberately preserves a destroyed explicit context's
     * opaque handle. Ask an operation that uses that context to distinguish
     * it from a valid current context without binding the Runtime primary. */
    CUdevice current_device = 0;
    result = cuCtxGetDevice(&current_device);
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaGetDeviceCount(int *count)
{
    if (!count)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = initialize_runtime();
    if (error != cudaSuccess)
        return remember_error(error);

    return remember_error(from_driver(cuDeviceGetCount(count)));
}

cudaError_t CUDARTAPI cudaGetDevice(int *device)
{
    if (!device)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    *device = g_current_device;
    return cudaSuccess;
}

static cudaError_t runtime_profiler_control(CUresult (*operation)(void))
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(operation()));
}

cudaError_t CUDARTAPI cudaProfilerStart(void)
{
    return runtime_profiler_control(cuProfilerStart);
}

cudaError_t CUDARTAPI cudaProfilerStop(void)
{
    return runtime_profiler_control(cuProfilerStop);
}

cudaError_t CUDARTAPI cudaSetDevice(int device)
{
    if (device != 0)
        return remember_error(cudaErrorInvalidDevice);

    cudaError_t error = initialize_runtime();
    if (error != cudaSuccess)
        return remember_error(error);
    error = bind_primary_context(device);
    if (error == cudaSuccess)
        g_current_device = device;
    return error;
}

cudaError_t CUDARTAPI cudaInitDevice(int device, unsigned int device_flags,
                                       unsigned int flags)
{
    if (device != 0)
        return remember_error(cudaErrorInvalidDevice);
    if ((flags & ~cudaInitDeviceFlagsAreValid) ||
        ((flags & cudaInitDeviceFlagsAreValid) &&
         !runtime_device_flags_valid(device_flags)))
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = initialize_runtime();
    if (error != cudaSuccess)
        return remember_error(error);
    CUcontext primary = NULL;
    error = retain_primary_context(device, &primary);
    if (error != cudaSuccess || !(flags & cudaInitDeviceFlagsAreValid))
        return error;

    return remember_error(from_driver(cuDevicePrimaryCtxSetFlags_v2(
        device, device_flags | cudaDeviceMapHost)));
}

cudaError_t CUDARTAPI cudaSetDeviceFlags(unsigned int flags)
{
    if (!runtime_device_flags_valid(flags))
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = initialize_runtime();
    if (error != cudaSuccess)
        return remember_error(error);

    CUresult result = nvkCuRuntimeSetDeviceFlags(flags);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    return cuda_runtime_ensure_context();
}

cudaError_t CUDARTAPI cudaGetDeviceFlags(unsigned int *flags)
{
    if (!flags)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    return remember_error(from_driver(cuCtxGetFlags(flags)));
}

cudaError_t CUDARTAPI cudaDeviceGetAttribute(int *value,
                                              enum cudaDeviceAttr attribute,
                                              int device)
{
    if (!value)
        return remember_error(cudaErrorInvalidValue);
    if (device != 0)
        return remember_error(cudaErrorInvalidDevice);

    cudaError_t error = initialize_runtime();
    if (error != cudaSuccess)
        return error;

    CUresult result = cuDeviceGetAttribute(value,
                                           (CUdevice_attribute)attribute,
                                           (CUdevice)device);
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaGetDeviceProperties_v2(struct cudaDeviceProp *prop,
                                                  int device)
{
    if (!prop)
        return remember_error(cudaErrorInvalidValue);
    if (device != 0)
        return remember_error(cudaErrorInvalidDevice);

    cudaError_t error = initialize_runtime();
    if (error != cudaSuccess)
        return error;
    return remember_error(nvkCuDeviceGetRuntimeProperties(prop, device));
}

cudaError_t CUDARTAPI cudaMalloc(void **device_pointer, size_t bytes)
{
    if (!device_pointer)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    if (!bytes) {
        *device_pointer = NULL;
        return cudaSuccess;
    }
    CUdeviceptr address = 0;
    CUresult result = cuMemAlloc_v2(&address, bytes);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));

    *device_pointer = (void *)(uintptr_t)address;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaFree(void *device_pointer)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    if (!device_pointer)
        return cudaSuccess;

    CUresult result = cuMemFree_v2((CUdeviceptr)(uintptr_t)device_pointer);
    return remember_error(from_device_pointer_result(result));
}

cudaError_t CUDARTAPI cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes)
{
    if (!free_bytes || !total_bytes)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    size_t queried_free = 0;
    size_t queried_total = 0;
    CUresult result = cuMemGetInfo_v2(&queried_free, &queried_total);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));

    *free_bytes = queried_free;
    *total_bytes = queried_total;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaHostAlloc(void **host_pointer,
                                    size_t bytes,
                                    unsigned int flags)
{
    if (!host_pointer || bytes == 0)
        return remember_error(cudaErrorInvalidValue);
    *host_pointer = NULL;

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUresult result = cuMemHostAlloc(host_pointer, bytes, flags);
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaMallocHost(void **host_pointer, size_t bytes)
{
    return cudaHostAlloc(host_pointer, bytes, cudaHostAllocDefault);
}

cudaError_t CUDARTAPI cudaFreeHost(void *host_pointer)
{
    if (!host_pointer)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuMemFreeHost(host_pointer)));
}

static cudaError_t memcpy_default_stream(void *destination,
                                         const void *source,
                                         size_t bytes,
                                         cudaMemcpyKind kind,
                                         bool per_thread)
{
    RuntimeCopyPointerInfo destination_info;
    RuntimeCopyPointerInfo source_info;
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault)
        return remember_error(cudaErrorInvalidMemcpyDirection);
    if (bytes == 0)
        return cudaSuccess;
    if (!destination || !source)
        return remember_error(cudaErrorInvalidValue);

    /* Before CUDA initialization no pinned allocations or streams exist.
     * An explicit CPU copy need not open the GPU driver. */
    if (kind == cudaMemcpyHostToHost) {
        CUcontext current;
        if (cuCtxGetCurrent(&current) == CUDA_ERROR_NOT_INITIALIZED) {
            cudaError_t error = nvkRuntimeValidateHostVMRange(
                source, bytes, false, false);
            if (error == cudaSuccess)
                error = nvkRuntimeValidateHostVMRange(
                    destination, bytes, true, false);
            if (error != cudaSuccess)
                return remember_error(error);
            memmove(destination, source, bytes);
            return cudaSuccess;
        }
    }
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    error = nvkRuntimeClassifyCopyPointer(destination, &destination_info);
    if (error != cudaSuccess)
        return remember_error(error);
    error = nvkRuntimeClassifyCopyPointer(source, &source_info);
    if (error != cudaSuccess)
        return remember_error(error);
    error = nvkRuntimeResolveCopyKind(&destination_info, &source_info, &kind);
    if (error != cudaSuccess)
        return remember_error(error);
    error = validate_memcpy_host_endpoints(destination, source, bytes, kind,
                                           &destination_info, &source_info);
    if (error != cudaSuccess)
        return remember_error(error);

    if (kind == cudaMemcpyHostToHost) {
        CUstream stream = per_thread ? CU_STREAM_PER_THREAD : CU_STREAM_LEGACY;
        error = from_driver(cuStreamSynchronize(stream));
        if (error != cudaSuccess)
            return remember_error(error);
        memmove(destination, source, bytes);
        return cudaSuccess;
    }

    CUdeviceptr destination_device = (CUdeviceptr)(uintptr_t)destination;
    CUdeviceptr source_device = (CUdeviceptr)(uintptr_t)source;
    CUresult result;

    switch (kind) {
    case cudaMemcpyHostToDevice:
        result = per_thread ? cuMemcpyHtoD_v2_ptds(destination_device, source, bytes)
                            : cuMemcpyHtoD_v2(destination_device, source, bytes);
        break;
    case cudaMemcpyDeviceToHost:
        result = per_thread ? cuMemcpyDtoH_v2_ptds(destination, source_device, bytes)
                            : cuMemcpyDtoH_v2(destination, source_device, bytes);
        break;
    case cudaMemcpyDeviceToDevice:
        result = per_thread ? cuMemcpyDtoD_v2_ptds(destination_device, source_device, bytes)
                            : cuMemcpyDtoD_v2(destination_device, source_device, bytes);
        break;
    default:
        return remember_error(cudaErrorInvalidMemcpyDirection);
    }

    return remember_error(from_device_pointer_result(result));
}

cudaError_t CUDARTAPI cudaMemcpy(void *destination, const void *source,
                                  size_t bytes, cudaMemcpyKind kind)
{
    return memcpy_default_stream(destination, source, bytes, kind, false);
}

cudaError_t CUDARTAPI cudaMemcpy_ptds(void *destination, const void *source,
                                       size_t bytes, cudaMemcpyKind kind)
{
    return memcpy_default_stream(destination, source, bytes, kind, true);
}

struct CudaRuntimeSymbolAddressQuery {
    void **device_pointer;
};

static cudaError_t query_symbol_address(CUdeviceptr address, size_t size, void *data)
{
    struct CudaRuntimeSymbolAddressQuery *query = data;
    (void)size;
    *query->device_pointer = (void *)(uintptr_t)address;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetSymbolAddress(void **device_pointer,
                                           const void *symbol)
{
    if (!device_pointer)
        return remember_error(cudaErrorInvalidValue);
    if (!symbol)
        return remember_error(cudaErrorInvalidSymbol);
    struct CudaRuntimeSymbolAddressQuery query = {
        .device_pointer = device_pointer
    };
    return remember_error(nvkCudaRuntimeWithGlobal(symbol, query_symbol_address,
                                                    &query));
}

struct CudaRuntimeSymbolSizeQuery {
    size_t *size;
};

static cudaError_t query_symbol_size(CUdeviceptr address, size_t size, void *data)
{
    struct CudaRuntimeSymbolSizeQuery *query = data;
    (void)address;
    *query->size = size;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGetSymbolSize(size_t *size, const void *symbol)
{
    if (!size)
        return remember_error(cudaErrorInvalidValue);
    if (!symbol)
        return remember_error(cudaErrorInvalidSymbol);
    struct CudaRuntimeSymbolSizeQuery query = {.size = size};
    return remember_error(nvkCudaRuntimeWithGlobal(symbol, query_symbol_size,
                                                    &query));
}

typedef struct CudaRuntimeSymbolCopy {
    bool to_symbol;
    bool asynchronous;
    bool per_thread_default;
    void *destination;
    const void *source;
    size_t count;
    size_t offset;
    cudaMemcpyKind kind;
    cudaStream_t stream;
} CudaRuntimeSymbolCopy;

static cudaError_t submit_symbol_copy(CUdeviceptr symbol_address,
                                      size_t symbol_size,
                                      void *data)
{
    CudaRuntimeSymbolCopy *copy = data;
    if (copy->offset > symbol_size || copy->count > symbol_size - copy->offset)
        return cudaErrorInvalidValue;
    if (copy->count == 0)
        return cudaSuccess;
    if (copy->offset > UINT64_MAX - symbol_address)
        return cudaErrorInvalidValue;

    CUdeviceptr symbol_range = symbol_address + copy->offset;
    CUdeviceptr destination_device = copy->to_symbol
        ? symbol_range : (CUdeviceptr)(uintptr_t)copy->destination;
    CUdeviceptr source_device = copy->to_symbol
        ? (CUdeviceptr)(uintptr_t)copy->source : symbol_range;
    CUresult result;

    if (symbol_range > UINT64_MAX - copy->count)
        return cudaErrorInvalidValue;

    if (copy->kind == cudaMemcpyDeviceToDevice) {
        if (source_device > UINT64_MAX - copy->count ||
            destination_device > UINT64_MAX - copy->count)
            return cudaErrorInvalidValue;
        if (source_device < destination_device + copy->count &&
            destination_device < source_device + copy->count)
            return cudaErrorInvalidValue;
    }

    if (copy->asynchronous) {
        switch (copy->kind) {
        case cudaMemcpyHostToDevice:
            result = cuMemcpyHtoDAsync_v2(destination_device, copy->source,
                                           copy->count, copy->stream);
            break;
        case cudaMemcpyDeviceToHost:
            result = cuMemcpyDtoHAsync_v2(copy->destination, source_device,
                                           copy->count, copy->stream);
            break;
        case cudaMemcpyDeviceToDevice:
            result = cuMemcpyDtoDAsync_v2(destination_device, source_device,
                                           copy->count, copy->stream);
            break;
        default:
            return cudaErrorInvalidMemcpyDirection;
        }
    } else {
        switch (copy->kind) {
        case cudaMemcpyHostToDevice:
            result = copy->per_thread_default
                ? cuMemcpyHtoD_v2_ptds(destination_device, copy->source, copy->count)
                : cuMemcpyHtoD_v2(destination_device, copy->source, copy->count);
            break;
        case cudaMemcpyDeviceToHost:
            result = copy->per_thread_default
                ? cuMemcpyDtoH_v2_ptds(copy->destination, source_device, copy->count)
                : cuMemcpyDtoH_v2(copy->destination, source_device, copy->count);
            break;
        case cudaMemcpyDeviceToDevice:
            result = copy->per_thread_default
                ? cuMemcpyDtoD_v2_ptds(destination_device, source_device, copy->count)
                : cuMemcpyDtoD_v2(destination_device, source_device, copy->count);
            break;
        default:
            return cudaErrorInvalidMemcpyDirection;
        }
    }
    return from_driver(result);
}

static cudaError_t memcpy_symbol_default_stream(void *destination,
                                                 const void *source,
                                                 const void *symbol,
                                                 size_t count,
                                                 size_t offset,
                                                 cudaMemcpyKind kind,
                                                 cudaStream_t stream,
                                                 bool to_symbol,
                                                 bool asynchronous,
                                                 bool per_thread_default)
{
    RuntimeCopyPointerInfo other_info;
    RuntimeCopyPointerInfo symbol_info = {.type = RUNTIME_COPY_DEVICE};
    cudaError_t error;

    if (!symbol)
        return remember_error(cudaErrorInvalidSymbol);
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault)
        return remember_error(cudaErrorInvalidMemcpyDirection);
    if (count != 0 && (to_symbol ? !source : !destination))
        return remember_error(cudaErrorInvalidValue);

    cudaMemcpyKind resolved_kind = kind;
    if (count == 0) {
        if (resolved_kind == cudaMemcpyDefault)
            resolved_kind = to_symbol ? cudaMemcpyHostToDevice
                                      : cudaMemcpyDeviceToHost;
        if (to_symbol && resolved_kind != cudaMemcpyHostToDevice &&
            resolved_kind != cudaMemcpyDeviceToDevice)
            return remember_error(cudaErrorInvalidMemcpyDirection);
        if (!to_symbol && resolved_kind != cudaMemcpyDeviceToHost &&
            resolved_kind != cudaMemcpyDeviceToDevice)
            return remember_error(cudaErrorInvalidMemcpyDirection);
    } else {
        error = cuda_runtime_ensure_context();
        if (error != cudaSuccess)
            return error;

        error = nvkRuntimeClassifyCopyPointer(to_symbol ? source : destination,
                                               &other_info);
        if (error != cudaSuccess)
            return remember_error(error);

        if (to_symbol) {
            error = nvkRuntimeResolveCopyKind(&symbol_info, &other_info,
                                              &resolved_kind);
            if (error != cudaSuccess)
                return remember_error(error);
            if (resolved_kind != cudaMemcpyHostToDevice &&
                resolved_kind != cudaMemcpyDeviceToDevice)
                return remember_error(cudaErrorInvalidMemcpyDirection);
            if (resolved_kind == cudaMemcpyHostToDevice) {
                error = nvkRuntimeValidateHostCopyEndpoint(source, count, false,
                                                            &other_info, false);
                if (error != cudaSuccess)
                    return remember_error(error);
            }
        } else {
            error = nvkRuntimeResolveCopyKind(&other_info, &symbol_info,
                                              &resolved_kind);
            if (error != cudaSuccess)
                return remember_error(error);
            if (resolved_kind != cudaMemcpyDeviceToHost &&
                resolved_kind != cudaMemcpyDeviceToDevice)
                return remember_error(cudaErrorInvalidMemcpyDirection);
            if (resolved_kind == cudaMemcpyDeviceToHost) {
                error = nvkRuntimeValidateHostCopyEndpoint(destination, count, true,
                                                            &other_info, false);
                if (error != cudaSuccess)
                    return remember_error(error);
            }
        }
    }

    if (asynchronous && count != 0) {
        error = cuda_runtime_ensure_context();
        if (error != cudaSuccess)
            return error;
        unsigned int ignored_flags = 0;
        CUresult result = cuStreamGetFlags(stream, &ignored_flags);
        if (result != CUDA_SUCCESS)
            return remember_error(from_driver(result));
    }

    CudaRuntimeSymbolCopy copy = {
        .to_symbol = to_symbol,
        .asynchronous = asynchronous,
        .per_thread_default = per_thread_default,
        .destination = destination,
        .source = source,
        .count = count,
        .offset = offset,
        .kind = resolved_kind,
        .stream = stream
    };
    return remember_error(nvkCudaRuntimeWithGlobal(symbol, submit_symbol_copy,
                                                    &copy));
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol(const void *symbol, const void *source,
                                         size_t count, size_t offset,
                                         cudaMemcpyKind kind)
{
    return memcpy_symbol_default_stream(NULL, source, symbol, count, offset,
                                        kind, NULL, true, false, false);
}

cudaError_t CUDARTAPI cudaMemcpyToSymbol_ptds(const void *symbol,
                                               const void *source,
                                               size_t count,
                                               size_t offset,
                                               cudaMemcpyKind kind)
{
    return memcpy_symbol_default_stream(NULL, source, symbol, count, offset,
                                        kind, NULL, true, false, true);
}

cudaError_t CUDARTAPI cudaMemcpyFromSymbol(void *destination,
                                           const void *symbol,
                                           size_t count,
                                           size_t offset,
                                           cudaMemcpyKind kind)
{
    return memcpy_symbol_default_stream(destination, NULL, symbol, count, offset,
                                        kind, NULL, false, false, false);
}

cudaError_t CUDARTAPI cudaMemcpyFromSymbol_ptds(void *destination,
                                                const void *symbol,
                                                size_t count,
                                                size_t offset,
                                                cudaMemcpyKind kind)
{
    return memcpy_symbol_default_stream(destination, NULL, symbol, count, offset,
                                        kind, NULL, false, false, true);
}

cudaError_t CUDARTAPI cudaMemcpyToSymbolAsync(const void *symbol,
                                              const void *source,
                                              size_t count,
                                              size_t offset,
                                              cudaMemcpyKind kind,
                                              cudaStream_t stream)
{
    return memcpy_symbol_default_stream(NULL, source, symbol, count, offset,
                                        kind, stream, true, true, false);
}

cudaError_t CUDARTAPI cudaMemcpyFromSymbolAsync(void *destination,
                                                const void *symbol,
                                                size_t count,
                                                size_t offset,
                                                cudaMemcpyKind kind,
                                                cudaStream_t stream)
{
    return memcpy_symbol_default_stream(destination, NULL, symbol, count, offset,
                                        kind, stream, false, true, false);
}

/* Batch descriptors cross the dylib boundary by representation. The Driver
 * reads byte snapshots, never type-punned Runtime pointers. */
_Static_assert(sizeof(void *) == sizeof(CUdeviceptr) &&
               _Alignof(void *) == _Alignof(CUdeviceptr), "batch address ABI");
_Static_assert(sizeof(struct cudaMemcpyAttributes) == sizeof(CUmemcpyAttributes) &&
               offsetof(struct cudaMemcpyAttributes, flags) == offsetof(CUmemcpyAttributes, flags),
               "batch attribute ABI");
_Static_assert(sizeof(struct cudaMemcpy3DOperand) == sizeof(CUmemcpy3DOperand) &&
               offsetof(struct cudaMemcpy3DOperand, op.ptr.ptr) == offsetof(CUmemcpy3DOperand, op.ptr.ptr) &&
               offsetof(struct cudaMemcpy3DOperand, op.ptr.rowLength) == offsetof(CUmemcpy3DOperand, op.ptr.rowLength) &&
               offsetof(struct cudaMemcpy3DOperand, op.ptr.layerHeight) == offsetof(CUmemcpy3DOperand, op.ptr.layerHeight),
               "batch operand ABI");
_Static_assert(sizeof(struct cudaMemcpy3DBatchOp) == sizeof(CUDA_MEMCPY3D_BATCH_OP) &&
               offsetof(struct cudaMemcpy3DBatchOp, extent) == offsetof(CUDA_MEMCPY3D_BATCH_OP, extent) &&
               offsetof(struct cudaMemcpy3DBatchOp, srcAccessOrder) == offsetof(CUDA_MEMCPY3D_BATCH_OP, srcAccessOrder) &&
               offsetof(struct cudaMemcpy3DBatchOp, flags) == offsetof(CUDA_MEMCPY3D_BATCH_OP, flags),
               "batch 3D operation ABI");

cudaError_t CUDARTAPI cudaMemcpyBatchAsync(void **dsts, void **srcs, size_t *sizes, size_t count,
    struct cudaMemcpyAttributes *attrs, size_t *indices, size_t num_attrs,
    size_t *failed, cudaStream_t stream)
{
    if (failed)
        *failed = SIZE_MAX;
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuMemcpyBatchAsync(
        (CUdeviceptr *)dsts, (CUdeviceptr *)srcs, sizes, count,
        (CUmemcpyAttributes *)attrs, indices, num_attrs, failed, stream)));
}

cudaError_t CUDARTAPI cudaMemcpyBatchAsync_ptsz(void **dsts, void **srcs, size_t *sizes, size_t count,
    struct cudaMemcpyAttributes *attrs, size_t *indices, size_t num_attrs,
    size_t *failed, cudaStream_t stream)
{
    return cudaMemcpyBatchAsync(dsts, srcs, sizes, count, attrs, indices, num_attrs,
                                failed, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpy3DBatchAsync(size_t count, struct cudaMemcpy3DBatchOp *ops,
    size_t *failed, unsigned long long flags, cudaStream_t stream)
{
    if (failed)
        *failed = SIZE_MAX;
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuMemcpy3DBatchAsync(
        count, (CUDA_MEMCPY3D_BATCH_OP *)ops, failed, flags, stream)));
}

cudaError_t CUDARTAPI cudaMemcpy3DBatchAsync_ptsz(size_t count, struct cudaMemcpy3DBatchOp *ops,
    size_t *failed, unsigned long long flags, cudaStream_t stream)
{
    return cudaMemcpy3DBatchAsync(count, ops, failed, flags, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void *destination,
                                      const void *source,
                                      size_t bytes,
                                      cudaMemcpyKind kind,
                                      cudaStream_t stream)
{
    RuntimeCopyPointerInfo destination_info;
    RuntimeCopyPointerInfo source_info;
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault)
        return remember_error(cudaErrorInvalidMemcpyDirection);
    if (bytes == 0)
        return cudaSuccess;
    if (!destination || !source)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    unsigned int ignored_flags = 0;
    CUresult result = cuStreamGetFlags(stream, &ignored_flags);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));

    error = nvkRuntimeClassifyCopyPointer(destination, &destination_info);
    if (error != cudaSuccess)
        return remember_error(error);
    error = nvkRuntimeClassifyCopyPointer(source, &source_info);
    if (error != cudaSuccess)
        return remember_error(error);
    error = nvkRuntimeResolveCopyKind(&destination_info, &source_info, &kind);
    if (error != cudaSuccess)
        return remember_error(error);
    error = validate_memcpy_host_endpoints(destination, source, bytes, kind,
                                           &destination_info, &source_info);
    if (error != cudaSuccess)
        return remember_error(error);

    if (kind == cudaMemcpyHostToHost) {
        result = cuStreamSynchronize(stream);
        if (result != CUDA_SUCCESS)
            return remember_error(from_driver(result));
        memmove(destination, source, bytes);
        return cudaSuccess;
    }

    CUdeviceptr destination_device = (CUdeviceptr)(uintptr_t)destination;
    CUdeviceptr source_device = (CUdeviceptr)(uintptr_t)source;
    switch (kind) {
    case cudaMemcpyHostToDevice:
        result = cuMemcpyHtoDAsync_v2(destination_device, source, bytes, stream);
        break;
    case cudaMemcpyDeviceToHost:
        result = cuMemcpyDtoHAsync_v2(destination, source_device, bytes, stream);
        break;
    case cudaMemcpyDeviceToDevice:
        result = cuMemcpyDtoDAsync_v2(destination_device, source_device,
                                      bytes, stream);
        break;
    default:
        return remember_error(cudaErrorInvalidMemcpyDirection);
    }
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaMemcpyPeerAsync(void *destination, int destination_device,
                                          const void *source, int source_device,
                                          size_t bytes, cudaStream_t stream)
{
    if (destination_device != 0 || source_device != 0)
        return remember_error(cudaErrorInvalidDevice);
    return cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice, stream);
}

static cudaError_t memset_default_stream(void *device_pointer, int value, size_t bytes,
                                         bool per_thread)
{
    if (bytes == 0)
        return cudaSuccess;
    if (!device_pointer)
        return remember_error(cudaErrorInvalidValue);

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUdeviceptr destination = (CUdeviceptr)(uintptr_t)device_pointer;
    const unsigned char byte = (unsigned char)value;
    CUresult result = per_thread ? cuMemsetD8_v2_ptds(destination, byte, bytes)
                                 : cuMemsetD8_v2(destination, byte, bytes);
    return remember_error(from_device_pointer_result(result));
}

cudaError_t CUDARTAPI cudaMemset(void *device_pointer, int value, size_t bytes)
{
    return memset_default_stream(device_pointer, value, bytes, false);
}

cudaError_t CUDARTAPI cudaMemset_ptds(void *device_pointer, int value, size_t bytes)
{
    return memset_default_stream(device_pointer, value, bytes, true);
}

cudaError_t CUDARTAPI cudaMemsetAsync(void *device_pointer,
                                      int value,
                                      size_t bytes,
                                      cudaStream_t stream)
{
    if (bytes == 0)
        return cudaSuccess;
    if (!device_pointer)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUresult result = cuMemsetD8Async(
        (CUdeviceptr)(uintptr_t)device_pointer,
        (unsigned char)value, bytes, stream);
    return remember_error(from_device_pointer_result(result));
}

cudaError_t CUDARTAPI cudaDeviceReset(void)
{
    cudaError_t error = initialize_runtime();
    if (error != cudaSuccess)
        return remember_error(error);

    CUcontext reset_context = NULL;
    int primary_reset = 0;
    CUresult result = nvkCuRuntimeReset((CUdevice)g_current_device, &reset_context,
                                        &primary_reset);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    error = nvkCudaRuntimeResetLaunchState(reset_context, !primary_reset);
    if (error != cudaSuccess)
        return remember_error(error);
    g_last_error = cudaSuccess;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaThreadExit(void)
{
    return cudaDeviceReset();
}

cudaError_t CUDARTAPI cudaDeviceSynchronize(void)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    return remember_error(from_driver(cuCtxSynchronize()));
}

cudaError_t CUDARTAPI cudaDeviceGetStreamPriorityRange(int *least_priority, int *greatest_priority)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuCtxGetStreamPriorityRange(least_priority,
                                                                 greatest_priority)));
}

cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t *stream)
{
    return cudaStreamCreateWithFlags(stream, cudaStreamDefault);
}

cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t *stream,
                                                unsigned int flags)
{
    return cudaStreamCreateWithPriority(stream, flags, 0);
}

cudaError_t CUDARTAPI cudaStreamCreateWithPriority(cudaStream_t *stream,
                                                   unsigned int flags, int priority)
{
    if (!stream)
        return remember_error(cudaErrorInvalidValue);
    *stream = NULL;

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUstream driver_stream = NULL;
    CUresult result = cuStreamCreateWithPriority(&driver_stream, flags, priority);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    *stream = driver_stream;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t stream)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuStreamDestroy(stream)));
}

cudaError_t CUDARTAPI cudaStreamQuery(cudaStream_t stream)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUresult result = cuStreamQuery(stream);
    /* Polling an unfinished operation is a normal status, not a new sticky
     * Runtime error. Preserve any previous error until cudaGetLastError. */
    if (result == CUDA_ERROR_NOT_READY)
        return cudaErrorNotReady;
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuStreamSynchronize(stream)));
}

cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t stream,
                                          cudaEvent_t event,
                                          unsigned int flags)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(
        cuStreamWaitEvent(stream, event, flags)));
}

cudaError_t CUDARTAPI cudaPointerGetAttributes(struct cudaPointerAttributes *attributes,
                                                const void *pointer)
{
    if (!attributes || !pointer)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    struct cudaPointerAttributes result = {0};
    unsigned int type = 0;
    CUdeviceptr device_alias = 0;
    CUpointer_attribute attrs[] = {
        CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
        CU_POINTER_ATTRIBUTE_DEVICE_POINTER, CU_POINTER_ATTRIBUTE_HOST_POINTER,
    };
    void *out[] = {&type, &result.device, &device_alias, &result.hostPointer};
    CUresult status = cuPointerGetAttributes(4, attrs, out, (CUdeviceptr)(uintptr_t)pointer);
    if (status != CUDA_SUCCESS)
        return remember_error(from_driver(status));
    result.devicePointer = (void *)(uintptr_t)device_alias;
    if (!type) {
        result.type = cudaMemoryTypeUnregistered;
        result.device = -1;
        result.hostPointer = (void *)pointer;
    } else {
        /* Runtime reports the physical storage even when queried by BDA. */
        result.type = result.hostPointer ? cudaMemoryTypeHost : cudaMemoryTypeDevice;
    }
    *attributes = result;
    return cudaSuccess;
}

/* The Runtime and Driver use the same opaque graph and node handles. */
#define DRIVER_GRAPH_CALL(call) do { \
    cudaError_t initialized = cuda_runtime_ensure_context(); \
    if (initialized != cudaSuccess) \
        return initialized; \
    return remember_error(from_driver(call)); \
} while (0)

cudaError_t CUDARTAPI cudaStreamBeginCapture(cudaStream_t stream, enum cudaStreamCaptureMode mode)
{
    DRIVER_GRAPH_CALL(cuStreamBeginCapture_v2(stream, (CUstreamCaptureMode)mode));
}

cudaError_t CUDARTAPI cudaStreamBeginCaptureToGraph(
    cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependency_data, size_t count,
    enum cudaStreamCaptureMode mode)
{
    DRIVER_GRAPH_CALL(cuStreamBeginCaptureToGraph(
        stream, graph, dependencies,
        (const CUgraphEdgeData *)dependency_data, count,
        (CUstreamCaptureMode)mode));
}

cudaError_t CUDARTAPI cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t *graph)
{
    DRIVER_GRAPH_CALL(cuStreamEndCapture(stream, graph));
}

cudaError_t CUDARTAPI cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode)
{
    if (!mode)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUstreamCaptureMode driver_mode = (CUstreamCaptureMode)*mode;
    error = from_driver(cuThreadExchangeStreamCaptureMode(&driver_mode));
    if (error == cudaSuccess)
        *mode = (cudaStreamCaptureMode)driver_mode;
    return remember_error(error);
}

cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v3(
    cudaStream_t stream, enum cudaStreamCaptureStatus *status,
    unsigned long long *id, cudaGraph_t *graph, const cudaGraphNode_t **dependencies,
    const cudaGraphEdgeData **edge_data, size_t *dependency_count)
{
    if (!status)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUstreamCaptureStatus driver_status;
    const CUgraphEdgeData *driver_edges;
    error = from_driver(cuStreamGetCaptureInfo_v3(stream, &driver_status, id, graph, dependencies,
                                                 edge_data ? &driver_edges : NULL, dependency_count));
    if (error == cudaSuccess && edge_data && driver_status == CU_STREAM_CAPTURE_STATUS_ACTIVE)
        *edge_data = (const cudaGraphEdgeData *)driver_edges;
    if (error == cudaSuccess)
        *status = (cudaStreamCaptureStatus)driver_status;
    return remember_error(error);
}

cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v2(
    cudaStream_t stream, enum cudaStreamCaptureStatus *status,
    unsigned long long *id, cudaGraph_t *graph,
    const cudaGraphNode_t **dependencies, size_t *dependency_count)
{
    return cudaStreamGetCaptureInfo_v3(stream, status, id, graph, dependencies, NULL,
                                       dependency_count);
}

cudaError_t CUDARTAPI cudaStreamIsCapturing(cudaStream_t stream, enum cudaStreamCaptureStatus *status)
{
    return cudaStreamGetCaptureInfo_v2(stream, status, NULL, NULL, NULL, NULL);
}

cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies(
    cudaStream_t stream, cudaGraphNode_t *dependencies, size_t count,
    unsigned int flags)
{
    DRIVER_GRAPH_CALL(cuStreamUpdateCaptureDependencies(stream, dependencies,
                                                        count, flags));
}

cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies_v2(
    cudaStream_t stream, cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependency_data, size_t count,
    unsigned int flags)
{
    DRIVER_GRAPH_CALL(cuStreamUpdateCaptureDependencies_v2(
        stream, dependencies, (const CUgraphEdgeData *)dependency_data,
        count, flags));
}

cudaError_t CUDARTAPI cudaGraphCreate(cudaGraph_t *graph, unsigned int flags)
{
    DRIVER_GRAPH_CALL(cuGraphCreate(graph, flags));
}

cudaError_t CUDARTAPI cudaGraphDestroy(cudaGraph_t graph)
{
    DRIVER_GRAPH_CALL(cuGraphDestroy(graph));
}

cudaError_t CUDARTAPI cudaGraphDestroyNode(cudaGraphNode_t node)
{
    DRIVER_GRAPH_CALL(cuGraphDestroyNode(node));
}

cudaError_t CUDARTAPI cudaGraphClone(cudaGraph_t *clone, cudaGraph_t original_graph)
{
    DRIVER_GRAPH_CALL(cuGraphClone(clone, original_graph));
}

cudaError_t CUDARTAPI cudaGraphNodeFindInClone(cudaGraphNode_t *clone_node,
                                               cudaGraphNode_t original_node,
                                               cudaGraph_t cloned_graph)
{
    DRIVER_GRAPH_CALL(cuGraphNodeFindInClone(clone_node, original_node, cloned_graph));
}

cudaError_t CUDARTAPI cudaGraphAddChildGraphNode(
    cudaGraphNode_t *out, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t count, cudaGraph_t child_graph)
{
    DRIVER_GRAPH_CALL(cuGraphAddChildGraphNode(
        out, graph, dependencies, count, child_graph));
}

cudaError_t CUDARTAPI cudaGraphChildGraphNodeGetGraph(
    cudaGraphNode_t node, cudaGraph_t *child_graph)
{
    DRIVER_GRAPH_CALL(cuGraphChildGraphNodeGetGraph(node, child_graph));
}

cudaError_t CUDARTAPI cudaGraphAddHostNode(
    cudaGraphNode_t *out, cudaGraph_t graph,
    const cudaGraphNode_t *dependencies, size_t count,
    const struct cudaHostNodeParams *candidate)
{
    if (!candidate)
        return remember_error(cudaErrorInvalidValue);
    const CUDA_HOST_NODE_PARAMS params = {
        .fn = (CUhostFn)candidate->fn,
        .userData = candidate->userData
    };
    DRIVER_GRAPH_CALL(cuGraphAddHostNode(out, graph, dependencies, count,
                                         &params));
}

cudaError_t CUDARTAPI cudaGraphHostNodeGetParams(
    cudaGraphNode_t node, struct cudaHostNodeParams *candidate)
{
    if (!candidate)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUDA_HOST_NODE_PARAMS params = {0};
    CUresult result = cuGraphHostNodeGetParams(node, &params);
    if (result == CUDA_SUCCESS) {
        candidate->fn = (cudaHostFn_t)params.fn;
        candidate->userData = params.userData;
    }
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaGraphHostNodeSetParams(
    cudaGraphNode_t node, const struct cudaHostNodeParams *candidate)
{
    if (!candidate)
        return remember_error(cudaErrorInvalidValue);
    const CUDA_HOST_NODE_PARAMS params = {
        .fn = (CUhostFn)candidate->fn,
        .userData = candidate->userData
    };
    DRIVER_GRAPH_CALL(cuGraphHostNodeSetParams(node, &params));
}

struct RuntimeGraphKernelNodeAdd {
    cudaGraphNode_t *node;
    cudaGraph_t graph;
    const cudaGraphNode_t *dependencies;
    size_t count;
    struct cudaKernelNodeParams params;
};

static CUDA_KERNEL_NODE_PARAMS_v2 runtime_graph_kernel_params(
    CUfunction function, const struct cudaKernelNodeParams *params)
{
    return (CUDA_KERNEL_NODE_PARAMS_v2){
        .func = function,
        .gridDimX = params->gridDim.x,
        .gridDimY = params->gridDim.y,
        .gridDimZ = params->gridDim.z,
        .blockDimX = params->blockDim.x,
        .blockDimY = params->blockDim.y,
        .blockDimZ = params->blockDim.z,
        .sharedMemBytes = params->sharedMemBytes,
        .kernelParams = params->kernelParams,
        .extra = params->extra,
        .kern = NULL,
        .ctx = NULL
    };
}

static cudaError_t add_runtime_graph_kernel_node(
    CUfunction function, NvkCudaGraphRuntimeFunctionKind function_kind,
    void *opaque)
{
    struct RuntimeGraphKernelNodeAdd *operation = opaque;
    const CUDA_KERNEL_NODE_PARAMS_v2 driver_params =
        runtime_graph_kernel_params(function, &operation->params);
    NvkCudaGraphRuntimeFunctionToken previous = {0};
    nvkCudaGraphRuntimeFunctionScopeEnter(operation->params.func,
                                          function_kind, &previous);
    CUresult result = cuGraphAddKernelNode_v2(
        operation->node, operation->graph, operation->dependencies,
        operation->count, &driver_params);
    nvkCudaGraphRuntimeFunctionScopeLeave(&previous);
    return from_driver(result);
}

cudaError_t CUDARTAPI cudaGraphAddKernelNode(
    cudaGraphNode_t *node, cudaGraph_t graph,
    const cudaGraphNode_t *dependencies, size_t count,
    const struct cudaKernelNodeParams *candidate)
{
    if (!candidate)
        return remember_error(cudaErrorInvalidValue);
    struct RuntimeGraphKernelNodeAdd operation = {
        .node = node,
        .graph = graph,
        .dependencies = dependencies,
        .count = count
    };
    memcpy(&operation.params, candidate, sizeof(operation.params));
    return nvkCudaRuntimeWithFunctionEx(operation.params.func,
                                        add_runtime_graph_kernel_node,
                                        &operation);
}

cudaError_t CUDARTAPI cudaGraphKernelNodeGetParams(
    cudaGraphNode_t node, struct cudaKernelNodeParams *candidate)
{
    if (!candidate)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUDA_KERNEL_NODE_PARAMS_v2 driver_params = {0};
    CUresult result = cuGraphKernelNodeGetParams_v2(node, &driver_params);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));

    NvkCudaGraphRuntimeFunctionToken runtime_token = {0};
    result = nvkCudaGraphRuntimeNodeGetFunctionToken(node, &runtime_token);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));

    void *function = (void *)driver_params.func;
    if (runtime_token.kind == NVK_CUDA_GRAPH_RUNTIME_FUNCTION_HOST ||
        runtime_token.kind == NVK_CUDA_GRAPH_RUNTIME_FUNCTION_KERNEL) {
        if (!runtime_token.token)
            return remember_error(cudaErrorInvalidDeviceFunction);
        function = (void *)runtime_token.token;
    } else if (runtime_token.kind != NVK_CUDA_GRAPH_RUNTIME_FUNCTION_NONE) {
        return remember_error(cudaErrorInvalidDeviceFunction);
    }

    struct cudaKernelNodeParams params = {
        .func = function,
        .gridDim = { driver_params.gridDimX, driver_params.gridDimY,
                     driver_params.gridDimZ },
        .blockDim = { driver_params.blockDimX, driver_params.blockDimY,
                      driver_params.blockDimZ },
        .sharedMemBytes = driver_params.sharedMemBytes,
        .kernelParams = driver_params.kernelParams,
        .extra = driver_params.extra
    };
    memcpy(candidate, &params, sizeof(params));
    return remember_error(cudaSuccess);
}

struct RuntimeGraphKernelNodeSet {
    cudaGraphNode_t node;
    struct cudaKernelNodeParams params;
};

static cudaError_t set_runtime_graph_kernel_node(
    CUfunction function, NvkCudaGraphRuntimeFunctionKind function_kind,
    void *opaque)
{
    struct RuntimeGraphKernelNodeSet *operation = opaque;
    const CUDA_KERNEL_NODE_PARAMS_v2 driver_params =
        runtime_graph_kernel_params(function, &operation->params);
    NvkCudaGraphRuntimeFunctionToken previous = {0};
    nvkCudaGraphRuntimeFunctionScopeEnter(operation->params.func,
                                          function_kind, &previous);
    CUresult result = cuGraphKernelNodeSetParams_v2(operation->node,
                                                    &driver_params);
    nvkCudaGraphRuntimeFunctionScopeLeave(&previous);
    return from_driver(result);
}

cudaError_t CUDARTAPI cudaGraphKernelNodeSetParams(
    cudaGraphNode_t node, const struct cudaKernelNodeParams *candidate)
{
    if (!candidate || !candidate->func)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    struct RuntimeGraphKernelNodeSet operation = {
        .node = node
    };
    memcpy(&operation.params, candidate, sizeof(operation.params));
    CUfunction function = (CUfunction)operation.params.func;
    CUmodule module = NULL;
    CUresult result = cuFuncGetModule(&module, function);
    /* Preserve direct CUfunction handles accepted by the Runtime bridge,
     * while letting host stubs and cudaKernel_t continue through Runtime
     * registration/library resolution. */
    if (result == CUDA_SUCCESS)
        return remember_error(set_runtime_graph_kernel_node(
            function, NVK_CUDA_GRAPH_RUNTIME_FUNCTION_NONE, &operation));
    if (result != CUDA_ERROR_NOT_FOUND && result != CUDA_ERROR_INVALID_HANDLE &&
        result != CUDA_ERROR_INVALID_VALUE)
        return remember_error(from_driver(result));
    return nvkCudaRuntimeWithFunctionEx(operation.params.func,
                                        set_runtime_graph_kernel_node,
                                        &operation);
}

cudaError_t CUDARTAPI cudaGraphAddEmptyNode(cudaGraphNode_t *node, cudaGraph_t graph,
                                            const cudaGraphNode_t *dependencies, size_t count)
{
    DRIVER_GRAPH_CALL(cuGraphAddEmptyNode(node, graph, dependencies, count));
}

static CUDA_MEMSET_NODE_PARAMS driver_graph_memset_params(
    const struct cudaMemsetParams *params)
{
    return (CUDA_MEMSET_NODE_PARAMS){
        .dst = (CUdeviceptr)(uintptr_t)params->dst,
        .pitch = params->pitch,
        .value = params->value,
        .elementSize = params->elementSize,
        .width = params->width,
        .height = params->height
    };
}

cudaError_t CUDARTAPI cudaGraphAddMemsetNode(
    cudaGraphNode_t *node, cudaGraph_t graph,
    const cudaGraphNode_t *dependencies, size_t count,
    const struct cudaMemsetParams *candidate)
{
    if (!candidate)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUcontext context = NULL;
    CUresult result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    CUDA_MEMSET_NODE_PARAMS params = driver_graph_memset_params(candidate);
    return remember_error(from_driver(cuGraphAddMemsetNode(
        node, graph, dependencies, count, &params, context)));
}

cudaError_t CUDARTAPI cudaGraphMemsetNodeSetParams(
    cudaGraphNode_t node, const struct cudaMemsetParams *candidate)
{
    if (!candidate)
        return remember_error(cudaErrorInvalidValue);
    CUDA_MEMSET_NODE_PARAMS params = driver_graph_memset_params(candidate);
    DRIVER_GRAPH_CALL(cuGraphMemsetNodeSetParams(node, &params));
}

cudaError_t CUDARTAPI cudaGraphExecMemsetNodeSetParams(
    cudaGraphExec_t exec, cudaGraphNode_t node,
    const struct cudaMemsetParams *candidate)
{
    if (!candidate)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUcontext context = NULL;
    CUresult result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    CUDA_MEMSET_NODE_PARAMS params = driver_graph_memset_params(candidate);
    return remember_error(from_driver(cuGraphExecMemsetNodeSetParams(
        exec, node, &params, context)));
}

cudaError_t CUDARTAPI cudaGraphExecHostNodeSetParams(
    cudaGraphExec_t exec, cudaGraphNode_t node,
    const struct cudaHostNodeParams *candidate)
{
    if (!candidate)
        return remember_error(cudaErrorInvalidValue);
    const CUDA_HOST_NODE_PARAMS params = {
        .fn = (CUhostFn)candidate->fn,
        .userData = candidate->userData
    };
    DRIVER_GRAPH_CALL(cuGraphExecHostNodeSetParams(exec, node, &params));
}

cudaError_t CUDARTAPI cudaGraphAddEventRecordNode(
    cudaGraphNode_t *out, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t count, cudaEvent_t event)
{
    DRIVER_GRAPH_CALL(cuGraphAddEventRecordNode(out, graph, dependencies, count, event));
}

cudaError_t CUDARTAPI cudaGraphAddEventWaitNode(
    cudaGraphNode_t *out, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t count, cudaEvent_t event)
{
    DRIVER_GRAPH_CALL(cuGraphAddEventWaitNode(out, graph, dependencies, count, event));
}

cudaError_t CUDARTAPI cudaGraphEventRecordNodeGetEvent(
    cudaGraphNode_t node, cudaEvent_t *event)
{
    DRIVER_GRAPH_CALL(cuGraphEventRecordNodeGetEvent(node, event));
}

cudaError_t CUDARTAPI cudaGraphEventRecordNodeSetEvent(
    cudaGraphNode_t node, cudaEvent_t event)
{
    DRIVER_GRAPH_CALL(cuGraphEventRecordNodeSetEvent(node, event));
}

cudaError_t CUDARTAPI cudaGraphExecEventRecordNodeSetEvent(
    cudaGraphExec_t exec, cudaGraphNode_t node, cudaEvent_t event)
{
    DRIVER_GRAPH_CALL(cuGraphExecEventRecordNodeSetEvent(exec, node, event));
}

cudaError_t CUDARTAPI cudaGraphEventWaitNodeGetEvent(
    cudaGraphNode_t node, cudaEvent_t *event)
{
    DRIVER_GRAPH_CALL(cuGraphEventWaitNodeGetEvent(node, event));
}

cudaError_t CUDARTAPI cudaGraphEventWaitNodeSetEvent(
    cudaGraphNode_t node, cudaEvent_t event)
{
    DRIVER_GRAPH_CALL(cuGraphEventWaitNodeSetEvent(node, event));
}

cudaError_t CUDARTAPI cudaGraphExecEventWaitNodeSetEvent(
    cudaGraphExec_t exec, cudaGraphNode_t node, cudaEvent_t event)
{
    DRIVER_GRAPH_CALL(cuGraphExecEventWaitNodeSetEvent(exec, node, event));
}

cudaError_t CUDARTAPI cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t *nodes, size_t *count)
{
    DRIVER_GRAPH_CALL(cuGraphGetNodes(graph, nodes, count));
}

cudaError_t CUDARTAPI cudaGraphGetRootNodes(
    cudaGraph_t graph, cudaGraphNode_t *root_nodes, size_t *count)
{
    DRIVER_GRAPH_CALL(cuGraphGetRootNodes(graph, root_nodes, count));
}

cudaError_t CUDARTAPI cudaGraphDebugDotPrint(cudaGraph_t graph, const char *path, unsigned int flags)
{
    DRIVER_GRAPH_CALL(cuGraphDebugDotPrint(graph, path,
        flags | CU_GRAPH_DEBUG_DOT_FLAGS_RUNTIME_TYPES));
}

cudaError_t CUDARTAPI cudaGraphGetEdges(cudaGraph_t graph, cudaGraphNode_t *from,
                                        cudaGraphNode_t *to, size_t *count)
{
    DRIVER_GRAPH_CALL(cuGraphGetEdges(graph, from, to, count));
}

cudaError_t CUDARTAPI cudaGraphGetEdges_v2(cudaGraph_t graph, cudaGraphNode_t *from,
    cudaGraphNode_t *to, cudaGraphEdgeData *edge_data, size_t *count)
{
    DRIVER_GRAPH_CALL(cuGraphGetEdges_v2(graph, from, to, (CUgraphEdgeData *)edge_data, count));
}

_Static_assert(sizeof(cudaGraphEdgeData) == sizeof(CUgraphEdgeData),
               "CUDA Runtime and Driver graph edge data ABI");

cudaError_t CUDARTAPI cudaGraphNodeGetDependencies(cudaGraphNode_t node,
                                                    cudaGraphNode_t *dependencies,
                                                    size_t *count)
{
    DRIVER_GRAPH_CALL(cuGraphNodeGetDependencies(node, dependencies, count));
}

cudaError_t CUDARTAPI cudaGraphNodeGetDependencies_v2(cudaGraphNode_t node,
                                                       cudaGraphNode_t *dependencies,
                                                       cudaGraphEdgeData *edge_data,
                                                       size_t *count)
{
    DRIVER_GRAPH_CALL(cuGraphNodeGetDependencies_v2(
        node, dependencies, (CUgraphEdgeData *)edge_data, count));
}

cudaError_t CUDARTAPI cudaGraphNodeGetDependentNodes(cudaGraphNode_t node,
                                                      cudaGraphNode_t *dependents,
                                                      size_t *count)
{
    DRIVER_GRAPH_CALL(cuGraphNodeGetDependentNodes(node, dependents, count));
}

cudaError_t CUDARTAPI cudaGraphNodeGetDependentNodes_v2(cudaGraphNode_t node,
                                                         cudaGraphNode_t *dependents,
                                                         cudaGraphEdgeData *edge_data,
                                                         size_t *count)
{
    DRIVER_GRAPH_CALL(cuGraphNodeGetDependentNodes_v2(
        node, dependents, (CUgraphEdgeData *)edge_data, count));
}

cudaError_t CUDARTAPI cudaGraphAddDependencies(cudaGraph_t graph,
                                                const cudaGraphNode_t *from,
                                                const cudaGraphNode_t *to,
                                                size_t count)
{
    DRIVER_GRAPH_CALL(cuGraphAddDependencies(graph, from, to, count));
}

cudaError_t CUDARTAPI cudaGraphAddDependencies_v2(cudaGraph_t graph,
                                                   const cudaGraphNode_t *from,
                                                   const cudaGraphNode_t *to,
                                                   const cudaGraphEdgeData *edge_data,
                                                   size_t count)
{
    DRIVER_GRAPH_CALL(cuGraphAddDependencies_v2(
        graph, from, to, (const CUgraphEdgeData *)edge_data, count));
}

cudaError_t CUDARTAPI cudaGraphRemoveDependencies(cudaGraph_t graph,
                                                   const cudaGraphNode_t *from,
                                                   const cudaGraphNode_t *to,
                                                   size_t count)
{
    DRIVER_GRAPH_CALL(cuGraphRemoveDependencies(graph, from, to, count));
}

cudaError_t CUDARTAPI cudaGraphRemoveDependencies_v2(cudaGraph_t graph,
                                                      const cudaGraphNode_t *from,
                                                      const cudaGraphNode_t *to,
                                                      const cudaGraphEdgeData *edge_data,
                                                      size_t count)
{
    DRIVER_GRAPH_CALL(cuGraphRemoveDependencies_v2(
        graph, from, to, (const CUgraphEdgeData *)edge_data, count));
}

cudaError_t CUDARTAPI cudaGraphNodeGetType(cudaGraphNode_t node, enum cudaGraphNodeType *type)
{
    if (!type)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUgraphNodeType driver_type;
    error = from_driver(cuGraphNodeGetType(node, &driver_type));
    if (error == cudaSuccess)
        *type = (enum cudaGraphNodeType)driver_type;
    return remember_error(error);
}

cudaError_t CUDARTAPI cudaGraphNodeSetEnabled(cudaGraphExec_t exec,
                                              cudaGraphNode_t node,
                                              unsigned int isEnabled)
{
    DRIVER_GRAPH_CALL(cuGraphNodeSetEnabled(exec, node, isEnabled));
}

cudaError_t CUDARTAPI cudaGraphNodeGetEnabled(cudaGraphExec_t exec,
                                              cudaGraphNode_t node,
                                              unsigned int *isEnabled)
{
    if (!isEnabled)
        return remember_error(cudaErrorInvalidValue);
    DRIVER_GRAPH_CALL(cuGraphNodeGetEnabled(exec, node, isEnabled));
}

typedef enum RuntimeGraphNodeAction {
    RUNTIME_GRAPH_ADD_NODE,
    RUNTIME_GRAPH_SET_NODE,
    RUNTIME_GRAPH_SET_EXEC_NODE,
} RuntimeGraphNodeAction;

struct RuntimeGraphNodeOperation {
    RuntimeGraphNodeAction action;
    cudaGraphNode_t *out;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaGraphNode_t node;
    const cudaGraphNode_t *dependencies;
    const cudaGraphEdgeData *edge_data;
    size_t count;
    CUgraphNodeParams params;
    CUmemAccessDesc allocation_access;
    const void *kernel_token;
};

static CUresult run_generic_graph_node(struct RuntimeGraphNodeOperation *operation)
{
    switch (operation->action) {
    case RUNTIME_GRAPH_ADD_NODE:
        return cuGraphAddNode_v2(operation->out, operation->graph, operation->dependencies,
                                 (const CUgraphEdgeData *)operation->edge_data,
                                 operation->count, &operation->params);
    case RUNTIME_GRAPH_SET_NODE:
        return cuGraphNodeSetParams(operation->node, &operation->params);
    case RUNTIME_GRAPH_SET_EXEC_NODE:
        return cuGraphExecNodeSetParams(operation->exec, operation->node, &operation->params);
    }
    return CUDA_ERROR_INVALID_VALUE;
}

static cudaError_t run_generic_graph_kernel(CUfunction function,
                                            NvkCudaGraphRuntimeFunctionKind kind,
                                            void *opaque)
{
    struct RuntimeGraphNodeOperation *operation = opaque;
    operation->params.kernel.func = function;
    NvkCudaGraphRuntimeFunctionToken previous = {0};
    nvkCudaGraphRuntimeFunctionScopeEnter(operation->kernel_token, kind, &previous);
    CUresult result = run_generic_graph_node(operation);
    nvkCudaGraphRuntimeFunctionScopeLeave(&previous);
    return from_driver(result);
}

static cudaError_t prepare_generic_graph_node(const struct cudaGraphNodeParams *params,
                                              CUcontext context,
                                              struct RuntimeGraphNodeOperation *operation)
{
    const unsigned char zeros[sizeof(params->reserved1)] = {0};
    if (params->reserved2 || memcmp(params->reserved0, zeros, sizeof(params->reserved0)))
        return cudaErrorInvalidValue;
    CUgraphNodeParams *driver = &operation->params;
    driver->type = (CUgraphNodeType)params->type;
    cudaError_t status = cudaSuccess;
    size_t bytes;
    switch (params->type) {
    case cudaGraphNodeTypeKernel: {
        struct cudaKernelNodeParams kernel;
        _Static_assert(sizeof(kernel) == sizeof(params->kernel), "Runtime kernel V2 layout");
        memcpy(&kernel, &params->kernel, sizeof(kernel));
        operation->kernel_token = kernel.func;
        driver->kernel = runtime_graph_kernel_params(NULL, &kernel);
        bytes = sizeof(params->kernel);
        break;
    }
    case cudaGraphNodeTypeMemcpy:
        if (params->memcpy.flags || memcmp(params->memcpy.reserved, zeros, sizeof(params->memcpy.reserved)))
            return cudaErrorInvalidValue;
        driver->memcpy.copyCtx = context;
        status = nvkRuntimePrepareGraphCopy(&params->memcpy.copyParams, &driver->memcpy.copyParams);
        bytes = sizeof(params->memcpy);
        break;
    case cudaGraphNodeTypeMemset: {
        struct cudaMemsetParams fill;
        _Static_assert(sizeof(fill) == sizeof(params->memset), "Runtime memset V2 layout");
        memcpy(&fill, &params->memset, sizeof(fill));
        const CUDA_MEMSET_NODE_PARAMS old = driver_graph_memset_params(&fill);
        _Static_assert(sizeof(old) == offsetof(CUDA_MEMSET_NODE_PARAMS_v2, ctx), "Driver memset V2 prefix");
        memcpy(&driver->memset, &old, sizeof(old));
        driver->memset.ctx = context;
        bytes = sizeof(params->memset);
        break;
    }
    case cudaGraphNodeTypeHost:
        driver->host.fn = (CUhostFn)params->host.fn;
        driver->host.userData = params->host.userData;
        bytes = sizeof(params->host);
        break;
    case cudaGraphNodeTypeGraph:
        driver->graph.graph = params->graph.graph;
        driver->graph.ownership = (CUgraphChildGraphNodeOwnership)params->graph.ownership;
        bytes = offsetof(struct cudaChildGraphNodeParams, ownership) + sizeof(params->graph.ownership);
        break;
    case cudaGraphNodeTypeEmpty:
        bytes = 0;
        break;
    case cudaGraphNodeTypeWaitEvent:
        driver->eventWait.event = params->eventWait.event;
        bytes = sizeof(params->eventWait);
        break;
    case cudaGraphNodeTypeEventRecord:
        driver->eventRecord.event = params->eventRecord.event;
        bytes = sizeof(params->eventRecord);
        break;
    case cudaGraphNodeTypeMemAlloc:
        bytes = sizeof(params->alloc);
        if (operation->action != RUNTIME_GRAPH_ADD_NODE)
            break;
        if (params->alloc.accessDescCount > 1 ||
            (params->alloc.accessDescCount && !params->alloc.accessDescs))
            return cudaErrorInvalidValue;
        _Static_assert(sizeof(driver->alloc.poolProps) == sizeof(params->alloc.poolProps),
                       "Driver and Runtime pool properties layout");
        memcpy(&driver->alloc.poolProps, &params->alloc.poolProps, sizeof(driver->alloc.poolProps));
        driver->alloc.bytesize = params->alloc.bytesize;
        if (params->alloc.accessDescCount) {
            _Static_assert(sizeof(operation->allocation_access) == sizeof(*params->alloc.accessDescs),
                           "Driver and Runtime memory access descriptor layout");
            memcpy(&operation->allocation_access, params->alloc.accessDescs,
                   sizeof(operation->allocation_access));
            driver->alloc.accessDescs = &operation->allocation_access;
            driver->alloc.accessDescCount = 1;
        }
        break;
    case cudaGraphNodeTypeMemFree:
        driver->free.dptr = (CUdeviceptr)(uintptr_t)params->free.dptr;
        bytes = sizeof(params->free);
        break;
    default:
        return cudaErrorNotSupported;
    }
    const unsigned char *payload = (const unsigned char *)params->reserved1;
    if (memcmp(payload + bytes, zeros, sizeof(zeros) - bytes))
        return cudaErrorInvalidValue;
    return status;
}

static cudaError_t execute_generic_graph_node(struct RuntimeGraphNodeOperation *operation,
                                               struct cudaGraphNodeParams *params)
{
    if (!params)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t status = cuda_runtime_ensure_context();
    if (status != cudaSuccess)
        return status;
    CUcontext context = NULL;
    CUresult result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));

    struct cudaGraphNodeParams candidate;
    memcpy(&candidate, params, sizeof(candidate));
    status = prepare_generic_graph_node(&candidate, context, operation);
    if (status != cudaSuccess)
        return remember_error(status);

    if (candidate.type == cudaGraphNodeTypeKernel) {
        if (!operation->kernel_token)
            return remember_error(cudaErrorInvalidValue);
        CUmodule module;
        CUfunction function = (CUfunction)operation->kernel_token;
        result = cuFuncGetModule(&module, function);
        if (result == CUDA_SUCCESS)
            return remember_error(run_generic_graph_kernel(
                function, NVK_CUDA_GRAPH_RUNTIME_FUNCTION_NONE, operation));
        if (result != CUDA_ERROR_NOT_FOUND && result != CUDA_ERROR_INVALID_HANDLE &&
            result != CUDA_ERROR_INVALID_VALUE)
            return remember_error(from_driver(result));
        return nvkCudaRuntimeWithFunctionEx(operation->kernel_token,
                                            run_generic_graph_kernel, operation);
    }

    result = run_generic_graph_node(operation);
    if (result == CUDA_SUCCESS && operation->action == RUNTIME_GRAPH_ADD_NODE &&
        candidate.type == cudaGraphNodeTypeMemAlloc)
        params->alloc.dptr = (void *)(uintptr_t)operation->params.alloc.dptr;
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaGraphAddNode_v2(
    cudaGraphNode_t *out, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *edge_data, size_t count, struct cudaGraphNodeParams *params)
{
    if (!out)
        return remember_error(cudaErrorInvalidValue);
    struct RuntimeGraphNodeOperation operation = {
        .action = RUNTIME_GRAPH_ADD_NODE, .out = out, .graph = graph,
        .dependencies = dependencies, .edge_data = edge_data, .count = count
    };
    return execute_generic_graph_node(&operation, params);
}

cudaError_t CUDARTAPI cudaGraphAddNode(
    cudaGraphNode_t *out, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t count, struct cudaGraphNodeParams *params)
{
    return cudaGraphAddNode_v2(out, graph, dependencies, NULL, count, params);
}

cudaError_t CUDARTAPI cudaGraphNodeSetParams(cudaGraphNode_t node, struct cudaGraphNodeParams *params)
{
    struct RuntimeGraphNodeOperation operation = {.action = RUNTIME_GRAPH_SET_NODE, .node = node};
    return execute_generic_graph_node(&operation, params);
}

cudaError_t CUDARTAPI cudaGraphExecNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node,
                                               struct cudaGraphNodeParams *params)
{
    if (!exec)
        return remember_error(cudaErrorInvalidValue);
    struct RuntimeGraphNodeOperation operation = {
        .action = RUNTIME_GRAPH_SET_EXEC_NODE, .exec = exec, .node = node
    };
    return execute_generic_graph_node(&operation, params);
}

cudaError_t CUDARTAPI cudaGraphKernelNodeGetAttribute(cudaGraphNode_t node, cudaKernelNodeAttrID attribute,
                                                      cudaKernelNodeAttrValue *value)
{
    if (!value)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUkernelNodeAttrValue driver_value;
    _Static_assert(sizeof(driver_value) == sizeof(*value), "CUDA kernel node attribute ABI");
    error = from_driver(cuGraphKernelNodeGetAttribute(node, (CUkernelNodeAttrID)attribute, &driver_value));
    if (error == cudaSuccess)
        memcpy(value, &driver_value, sizeof(*value));
    return remember_error(error);
}

cudaError_t CUDARTAPI cudaGraphInstantiateWithFlags(cudaGraphExec_t *exec, cudaGraph_t graph,
                                                    unsigned long long flags)
{
    DRIVER_GRAPH_CALL(cuGraphInstantiateWithFlags(exec, graph, flags));
}

cudaError_t CUDARTAPI cudaGraphInstantiate(cudaGraphExec_t *exec, cudaGraph_t graph,
                                           unsigned long long flags)
{
    return cudaGraphInstantiateWithFlags(exec, graph, flags);
}

static cudaError_t instantiate_with_params(cudaGraphExec_t *exec, cudaGraph_t graph,
                                           cudaGraphInstantiateParams *params, bool per_thread)
{
    if (exec)
        *exec = NULL;
    if (!params)
        return remember_error(cudaErrorInvalidValue);
    params->result_out = cudaGraphInstantiateError;
    params->errNode_out = NULL;
    if (!exec)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t status = cuda_runtime_ensure_context();
    if (status != cudaSuccess)
        return status;
    CUDA_GRAPH_INSTANTIATE_PARAMS driver = {.flags = params->flags};
    if (params->flags & cudaGraphInstantiateFlagUpload)
        driver.hUploadStream = params->uploadStream;
    CUresult result = per_thread ? cuGraphInstantiateWithParams_ptsz(exec, graph, &driver)
                                 : cuGraphInstantiateWithParams(exec, graph, &driver);
    params->result_out = (cudaGraphInstantiateResult)driver.result_out;
    params->errNode_out = driver.hErrNode_out;
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaGraphInstantiateWithParams(
    cudaGraphExec_t *exec, cudaGraph_t graph, cudaGraphInstantiateParams *params)
{
    return instantiate_with_params(exec, graph, params, false);
}

cudaError_t CUDARTAPI cudaGraphInstantiateWithParams_ptsz(
    cudaGraphExec_t *exec, cudaGraph_t graph, cudaGraphInstantiateParams *params)
{
    return instantiate_with_params(exec, graph, params, true);
}

cudaError_t CUDARTAPI cudaGraphExecGetFlags(cudaGraphExec_t exec, unsigned long long *flags)
{
    DRIVER_GRAPH_CALL(cuGraphExecGetFlags(exec, flags));
}

cudaError_t CUDARTAPI cudaGraphUpload(cudaGraphExec_t exec, cudaStream_t stream)
{
    DRIVER_GRAPH_CALL(cuGraphUpload(exec, stream));
}

cudaError_t CUDARTAPI cudaGraphUpload_ptsz(cudaGraphExec_t exec, cudaStream_t stream)
{
    return cudaGraphUpload(exec, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream)
{
    DRIVER_GRAPH_CALL(cuGraphLaunch(exec, stream));
}

cudaError_t CUDARTAPI cudaGraphExecDestroy(cudaGraphExec_t exec)
{
    DRIVER_GRAPH_CALL(cuGraphExecDestroy(exec));
}

struct RuntimeGraphKernelNodeUpdate {
    cudaGraphExec_t exec;
    cudaGraphNode_t node;
    struct cudaKernelNodeParams params;
};

static cudaError_t update_runtime_graph_kernel_node(
    CUfunction function, NvkCudaGraphRuntimeFunctionKind function_kind,
    void *opaque)
{
    struct RuntimeGraphKernelNodeUpdate *operation = opaque;
    const CUDA_KERNEL_NODE_PARAMS_v2 driver_params =
        runtime_graph_kernel_params(function, &operation->params);
    NvkCudaGraphRuntimeFunctionToken previous = {0};
    nvkCudaGraphRuntimeFunctionScopeEnter(operation->params.func,
                                          function_kind, &previous);
    CUresult result = cuGraphExecKernelNodeSetParams_v2(
        operation->exec, operation->node, &driver_params);
    nvkCudaGraphRuntimeFunctionScopeLeave(&previous);
    return from_driver(result);
}

cudaError_t CUDARTAPI cudaGraphExecKernelNodeSetParams(
    cudaGraphExec_t exec, cudaGraphNode_t node,
    const struct cudaKernelNodeParams *params)
{
    if (!params || !params->func)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    struct RuntimeGraphKernelNodeUpdate operation = {
        .exec = exec,
        .node = node,
        .params = *params,
    };
    CUfunction function = (CUfunction)operation.params.func;
    CUmodule module = NULL;
    CUresult result = cuFuncGetModule(&module, function);
    /* Preserve direct CUfunction handles accepted by the existing Runtime
     * bridge, while allowing host stubs and cudaKernel_t through resolution. */
    if (result == CUDA_SUCCESS)
        return remember_error(update_runtime_graph_kernel_node(
            function, NVK_CUDA_GRAPH_RUNTIME_FUNCTION_NONE, &operation));
    if (result != CUDA_ERROR_NOT_FOUND && result != CUDA_ERROR_INVALID_HANDLE &&
        result != CUDA_ERROR_INVALID_VALUE)
        return remember_error(from_driver(result));
    return nvkCudaRuntimeWithFunctionEx(operation.params.func,
                                        update_runtime_graph_kernel_node,
                                        &operation);
}

cudaError_t CUDARTAPI cudaGraphExecChildGraphNodeSetParams(
    cudaGraphExec_t exec, cudaGraphNode_t node, cudaGraph_t child_graph)
{
    DRIVER_GRAPH_CALL(cuGraphExecChildGraphNodeSetParams(exec, node, child_graph));
}

cudaError_t CUDARTAPI cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph,
                                         cudaGraphExecUpdateResultInfo *info)
{
    if (!info)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUgraphExecUpdateResultInfo driver_info;
    error = from_driver(cuGraphExecUpdate_v2(exec, graph, &driver_info));
    *info = (cudaGraphExecUpdateResultInfo){
        .result = (enum cudaGraphExecUpdateResult)driver_info.result,
        .errorNode = driver_info.errorNode,
        .errorFromNode = driver_info.errorFromNode
    };
    return remember_error(error);
}
#undef DRIVER_GRAPH_CALL

cudaError_t CUDARTAPI cudaMemcpyAsync_ptsz(void *dst, const void *src, size_t bytes,
                                           cudaMemcpyKind kind, cudaStream_t stream)
{
    return cudaMemcpyAsync(dst, src, bytes, kind, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpyToSymbolAsync_ptsz(
    const void *symbol, const void *source, size_t count, size_t offset,
    cudaMemcpyKind kind, cudaStream_t stream)
{
    return cudaMemcpyToSymbolAsync(symbol, source, count, offset, kind,
                                   stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpyFromSymbolAsync_ptsz(
    void *destination, const void *symbol, size_t count, size_t offset,
    cudaMemcpyKind kind, cudaStream_t stream)
{
    return cudaMemcpyFromSymbolAsync(destination, symbol, count, offset, kind,
                                     stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemsetAsync_ptsz(void *pointer, int value, size_t bytes,
                                           cudaStream_t stream)
{
    return cudaMemsetAsync(pointer, value, bytes, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaStreamSynchronize_ptsz(cudaStream_t stream)
{
    return cudaStreamSynchronize(stream ? stream : cudaStreamPerThread);
}

struct RuntimeCallback {
    cudaStreamCallback_t function;
    void *data;
};

static void CUDA_CB runtime_callback(CUstream stream, CUresult status, void *opaque)
{
    struct RuntimeCallback task = *(struct RuntimeCallback *)opaque;
    free(opaque);
    task.function(stream, from_driver(status), task.data);
}

cudaError_t CUDARTAPI cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t callback,
                                           void *data, unsigned int flags)
{
    if (!callback || flags)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    struct RuntimeCallback *task = malloc(sizeof(*task));
    if (!task)
        return remember_error(cudaErrorMemoryAllocation);
    *task = (struct RuntimeCallback){callback, data};
    CUresult result = cuStreamAddCallback(stream, runtime_callback, task, flags);
    if (result != CUDA_SUCCESS)
        free(task);
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaStreamAddCallback_ptsz(cudaStream_t stream, cudaStreamCallback_t callback,
                                                void *data, unsigned int flags)
{
    return cudaStreamAddCallback(stream ? stream : cudaStreamPerThread, callback, data, flags);
}

cudaError_t CUDARTAPI cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t function,
                                        void *data)
{
    if (!function)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuLaunchHostFunc(stream, function, data)));
}

cudaError_t CUDARTAPI cudaLaunchHostFunc_ptsz(cudaStream_t stream, cudaHostFn_t function,
                                             void *data)
{
    return cudaLaunchHostFunc(stream ? stream : cudaStreamPerThread, function, data);
}

cudaError_t CUDARTAPI cudaStreamQuery_ptsz(cudaStream_t stream)
{
    return cudaStreamQuery(stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaEventRecord_ptsz(cudaEvent_t event, cudaStream_t stream)
{
    return cudaEventRecord(event, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaEventRecordWithFlags_ptsz(cudaEvent_t event, cudaStream_t stream,
                                                    unsigned int flags)
{
    return cudaEventRecordWithFlags(event, stream ? stream : cudaStreamPerThread, flags);
}

cudaError_t CUDARTAPI cudaStreamWaitEvent_ptsz(cudaStream_t stream, cudaEvent_t event,
                                               unsigned int flags)
{
    return cudaStreamWaitEvent(stream ? stream : cudaStreamPerThread, event, flags);
}

cudaError_t CUDARTAPI cudaStreamBeginCapture_ptsz(cudaStream_t stream, enum cudaStreamCaptureMode mode)
{
    return cudaStreamBeginCapture(stream ? stream : cudaStreamPerThread, mode);
}

cudaError_t CUDARTAPI cudaStreamBeginCaptureToGraph_ptsz(
    cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependency_data, size_t count,
    enum cudaStreamCaptureMode mode)
{
    return cudaStreamBeginCaptureToGraph(
        stream ? stream : cudaStreamPerThread, graph, dependencies,
        dependency_data, count, mode);
}

cudaError_t CUDARTAPI cudaStreamEndCapture_ptsz(cudaStream_t stream, cudaGraph_t *graph)
{
    return cudaStreamEndCapture(stream ? stream : cudaStreamPerThread, graph);
}

cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v2_ptsz(
    cudaStream_t stream, enum cudaStreamCaptureStatus *status,
    unsigned long long *id, cudaGraph_t *graph,
    const cudaGraphNode_t **dependencies, size_t *dependency_count)
{
    return cudaStreamGetCaptureInfo_v2(stream ? stream : cudaStreamPerThread, status, id,
                                       graph, dependencies, dependency_count);
}

cudaError_t CUDARTAPI cudaStreamGetCaptureInfo_v3_ptsz(
    cudaStream_t stream, enum cudaStreamCaptureStatus *status,
    unsigned long long *id, cudaGraph_t *graph, const cudaGraphNode_t **dependencies,
    const cudaGraphEdgeData **edge_data, size_t *dependency_count)
{
    return cudaStreamGetCaptureInfo_v3(stream ? stream : cudaStreamPerThread, status, id,
                                       graph, dependencies, edge_data, dependency_count);
}

cudaError_t CUDARTAPI cudaStreamIsCapturing_ptsz(cudaStream_t stream, enum cudaStreamCaptureStatus *status)
{
    return cudaStreamIsCapturing(stream ? stream : cudaStreamPerThread, status);
}

cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies_ptsz(
    cudaStream_t stream, cudaGraphNode_t *dependencies, size_t count,
    unsigned int flags)
{
    return cudaStreamUpdateCaptureDependencies(
        stream ? stream : cudaStreamPerThread, dependencies, count, flags);
}

cudaError_t CUDARTAPI cudaStreamUpdateCaptureDependencies_v2_ptsz(
    cudaStream_t stream, cudaGraphNode_t *dependencies,
    const cudaGraphEdgeData *dependency_data, size_t count, unsigned int flags)
{
    return cudaStreamUpdateCaptureDependencies_v2(
        stream ? stream : cudaStreamPerThread, dependencies, dependency_data,
        count, flags);
}

cudaError_t CUDARTAPI cudaGraphLaunch_ptsz(cudaGraphExec_t exec, cudaStream_t stream)
{
    return cudaGraphLaunch(exec, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaStreamGetFlags(cudaStream_t stream,
                                         unsigned int *flags)
{
    if (!flags)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuStreamGetFlags(stream, flags)));
}

cudaError_t CUDARTAPI cudaStreamGetPriority(cudaStream_t stream, int *priority)
{
    if (!priority)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuStreamGetPriority(stream, priority)));
}

cudaError_t CUDARTAPI cudaStreamGetId(cudaStream_t stream,
                                      unsigned long long *stream_id)
{
    if (!stream_id)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuStreamGetId(stream, stream_id)));
}

cudaError_t CUDARTAPI cudaStreamGetDevice(cudaStream_t stream, int *device)
{
    if (!device)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuStreamGetDevice(stream, device)));
}

cudaError_t CUDARTAPI cudaStreamGetFlags_ptsz(cudaStream_t stream, unsigned int *flags)
{
    return cudaStreamGetFlags(stream ? stream : cudaStreamPerThread, flags);
}

cudaError_t CUDARTAPI cudaStreamGetPriority_ptsz(cudaStream_t stream, int *priority)
{
    return cudaStreamGetPriority(stream ? stream : cudaStreamPerThread, priority);
}

cudaError_t CUDARTAPI cudaStreamGetId_ptsz(cudaStream_t stream,
                                           unsigned long long *stream_id)
{
    return cudaStreamGetId(stream ? stream : cudaStreamPerThread, stream_id);
}

cudaError_t CUDARTAPI cudaStreamGetDevice_ptsz(cudaStream_t stream, int *device)
{
    return cudaStreamGetDevice(stream ? stream : cudaStreamPerThread, device);
}

cudaError_t CUDARTAPI cudaEventCreate(cudaEvent_t *event)
{
    return cudaEventCreateWithFlags(event, cudaEventDefault);
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t *event,
                                               unsigned int flags)
{
    if (!event)
        return remember_error(cudaErrorInvalidValue);
    *event = NULL;

    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;

    CUevent driver_event = NULL;
    CUresult result = cuEventCreate(&driver_event, flags);
    if (result != CUDA_SUCCESS)
        return remember_error(from_driver(result));
    *event = driver_event;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuEventDestroy(event)));
}

cudaError_t CUDARTAPI cudaIpcGetEventHandle(cudaIpcEventHandle_t *handle,
                                           cudaEvent_t event)
{
    if (!handle)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUipcEventHandle driver_handle;
    _Static_assert(sizeof(*handle) == sizeof(driver_handle), "CUDA IPC event handle ABI");
    CUresult result = cuIpcGetEventHandle(&driver_handle, event);
    if (result == CUDA_SUCCESS)
        memcpy(handle, &driver_handle, sizeof(driver_handle));
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaIpcOpenEventHandle(cudaEvent_t *event,
                                            cudaIpcEventHandle_t handle)
{
    if (!event)
        return remember_error(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUipcEventHandle driver_handle;
    memcpy(&driver_handle, &handle, sizeof(driver_handle));
    return remember_error(from_driver(cuIpcOpenEventHandle(event, driver_handle)));
}

cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
{
    return cudaEventRecordWithFlags(event, stream, cudaEventRecordDefault);
}

cudaError_t CUDARTAPI cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream,
                                               unsigned int flags)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuEventRecordWithFlags(event, stream, flags)));
}

cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t event)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUresult result = cuEventQuery(event);
    /* Match cudaStreamQuery's non-error polling behavior. */
    if (result == CUDA_ERROR_NOT_READY)
        return cudaErrorNotReady;
    return remember_error(from_driver(result));
}

cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t event)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuEventSynchronize(event)));
}

cudaError_t CUDARTAPI cudaEventElapsedTime(float *milliseconds,
                                           cudaEvent_t start,
                                           cudaEvent_t end)
{
    if (!milliseconds)
        return remember_error(cudaErrorInvalidValue);
    if (!start || !end)
        return remember_error(cudaErrorInvalidResourceHandle);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return remember_error(from_driver(cuEventElapsedTime(milliseconds, start, end)));
}

cudaError_t CUDARTAPI cudaEventElapsedTime_v2(float *milliseconds, cudaEvent_t start,
                                             cudaEvent_t end)
{
    return cudaEventElapsedTime(milliseconds, start, end);
}

cudaError_t CUDARTAPI cudaGetLastError(void)
{
    cudaError_t error = g_last_error;
    g_last_error = cudaSuccess;
    return error;
}

cudaError_t CUDARTAPI cudaPeekAtLastError(void)
{
    return g_last_error;
}

const char *CUDARTAPI cudaGetErrorName(cudaError_t error)
{
    switch (error) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorInvalidSymbol: return "cudaErrorInvalidSymbol";
    case cudaErrorInvalidConfiguration: return "cudaErrorInvalidConfiguration";
    case cudaErrorInvalidPitchValue: return "cudaErrorInvalidPitchValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    case cudaErrorInitializationError: return "cudaErrorInitializationError";
    case cudaErrorCudartUnloading: return "cudaErrorCudartUnloading";
    case cudaErrorInvalidDevicePointer: return "cudaErrorInvalidDevicePointer";
    case cudaErrorInvalidDeviceFunction: return "cudaErrorInvalidDeviceFunction";
    case cudaErrorNoDevice: return "cudaErrorNoDevice";
    case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
    case cudaErrorInvalidChannelDescriptor: return "cudaErrorInvalidChannelDescriptor";
    case cudaErrorInvalidMemcpyDirection: return "cudaErrorInvalidMemcpyDirection";
    case cudaErrorPeerAccessAlreadyEnabled: return "cudaErrorPeerAccessAlreadyEnabled";
    case cudaErrorPeerAccessNotEnabled: return "cudaErrorPeerAccessNotEnabled";
    case cudaErrorHostMemoryAlreadyRegistered: return "cudaErrorHostMemoryAlreadyRegistered";
    case cudaErrorHostMemoryNotRegistered: return "cudaErrorHostMemoryNotRegistered";
    case cudaErrorNotReady: return "cudaErrorNotReady";
    case cudaErrorDeviceUninitialized: return "cudaErrorDeviceUninitialized";
    case cudaErrorContextIsDestroyed: return "cudaErrorContextIsDestroyed";
    case cudaErrorInvalidKernelImage: return "cudaErrorInvalidKernelImage";
    case cudaErrorNoKernelImageForDevice: return "cudaErrorNoKernelImageForDevice";
    case cudaErrorInvalidPtx: return "cudaErrorInvalidPtx";
    case cudaErrorJitCompilerNotFound: return "cudaErrorJitCompilerNotFound";
    case cudaErrorUnsupportedPtxVersion: return "cudaErrorUnsupportedPtxVersion";
    case cudaErrorFileNotFound: return "cudaErrorFileNotFound";
    case cudaErrorSymbolNotFound: return "cudaErrorSymbolNotFound";
    case cudaErrorOperatingSystem: return "cudaErrorOperatingSystem";
    case cudaErrorInvalidResourceHandle: return "cudaErrorInvalidResourceHandle";
    case cudaErrorArrayIsMapped: return "cudaErrorArrayIsMapped";
    case cudaErrorAlreadyMapped: return "cudaErrorAlreadyMapped";
    case cudaErrorNotMapped: return "cudaErrorNotMapped";
    case cudaErrorNotPermitted: return "cudaErrorNotPermitted";
    case cudaErrorNotSupported: return "cudaErrorNotSupported";
    case cudaErrorLaunchOutOfResources: return "cudaErrorLaunchOutOfResources";
    case cudaErrorIllegalState: return "cudaErrorIllegalState";
    case cudaErrorStreamCaptureUnsupported: return "cudaErrorStreamCaptureUnsupported";
    case cudaErrorStreamCaptureInvalidated: return "cudaErrorStreamCaptureInvalidated";
    case cudaErrorStreamCaptureMerge: return "cudaErrorStreamCaptureMerge";
    case cudaErrorStreamCaptureUnmatched: return "cudaErrorStreamCaptureUnmatched";
    case cudaErrorStreamCaptureUnjoined: return "cudaErrorStreamCaptureUnjoined";
    case cudaErrorStreamCaptureWrongThread: return "cudaErrorStreamCaptureWrongThread";
    case cudaErrorStreamCaptureIsolation: return "cudaErrorStreamCaptureIsolation";
    case cudaErrorStreamCaptureImplicit: return "cudaErrorStreamCaptureImplicit";
    case cudaErrorCapturedEvent: return "cudaErrorCapturedEvent";
    case cudaErrorGraphExecUpdateFailure: return "cudaErrorGraphExecUpdateFailure";
    case cudaErrorUnknown: return "cudaErrorUnknown";
    default: return "unrecognized error code";
    }
}

const char *CUDARTAPI cudaGetErrorString(cudaError_t error)
{
    switch (error) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "one or more arguments are outside the supported range";
    case cudaErrorInvalidSymbol: return "the requested device symbol is not registered";
    case cudaErrorInvalidConfiguration: return "invalid configuration argument";
    case cudaErrorInvalidPitchValue: return "invalid pitch argument";
    case cudaErrorMemoryAllocation: return "device memory allocation failed";
    case cudaErrorInitializationError: return "the CUDA driver compatibility layer could not initialize";
    case cudaErrorCudartUnloading: return "CUDA Runtime calls are unavailable during process shutdown";
    case cudaErrorInvalidDevicePointer: return "a device pointer is invalid or out of range";
    case cudaErrorInvalidDeviceFunction: return "the kernel has no compatible image for this GPU";
    case cudaErrorNoDevice: return "no supported NVIDIA device was found";
    case cudaErrorInvalidDevice: return "the requested CUDA device index is invalid";
    case cudaErrorInvalidChannelDescriptor: return "invalid channel descriptor";
    case cudaErrorInvalidMemcpyDirection: return "the requested memory-copy direction is invalid";
    case cudaErrorPeerAccessAlreadyEnabled: return "peer access is already enabled";
    case cudaErrorPeerAccessNotEnabled: return "peer access is not enabled";
    case cudaErrorHostMemoryAlreadyRegistered: return "host memory is already registered";
    case cudaErrorHostMemoryNotRegistered: return "host memory is not registered";
    case cudaErrorNotReady: return "the requested stream or event has unfinished GPU work";
    case cudaErrorDeviceUninitialized: return "there is no valid current CUDA context";
    case cudaErrorContextIsDestroyed: return "the current CUDA context has been destroyed";
    case cudaErrorInvalidKernelImage: return "the kernel image is invalid or unsupported";
    case cudaErrorNoKernelImageForDevice: return "the library contains no compatible image for this GPU";
    case cudaErrorInvalidPtx: return "PTX compilation failed";
    case cudaErrorJitCompilerNotFound: return "the PTX JIT compiler is unavailable";
    case cudaErrorUnsupportedPtxVersion: return "the PTX version is unsupported";
    case cudaErrorFileNotFound: return "the requested file was not found";
    case cudaErrorSymbolNotFound: return "the name does not match a symbol in the CUDA library";
    case cudaErrorOperatingSystem: return "an operating system call failed";
    case cudaErrorInvalidResourceHandle: return "a CUDA resource handle is invalid";
    case cudaErrorArrayIsMapped: return "the array still has a physical mapping";
    case cudaErrorAlreadyMapped: return "the resource is already mapped";
    case cudaErrorNotMapped: return "the resource has no backing memory";
    case cudaErrorNotPermitted: return "the requested CUDA Runtime API operation is not permitted";
    case cudaErrorNotSupported: return "the requested CUDA Runtime API operation is not supported";
    case cudaErrorLaunchOutOfResources: return "too many resources requested for launch";
    case cudaErrorIllegalState:
    case cudaErrorStreamCaptureUnsupported:
    case cudaErrorStreamCaptureInvalidated:
    case cudaErrorStreamCaptureMerge:
    case cudaErrorStreamCaptureUnmatched:
    case cudaErrorStreamCaptureUnjoined:
    case cudaErrorStreamCaptureIsolation:
    case cudaErrorStreamCaptureImplicit:
    case cudaErrorCapturedEvent:
    case cudaErrorStreamCaptureWrongThread:
    case cudaErrorGraphExecUpdateFailure:
    {
        const char *description = NULL;
        (void)cuGetErrorString((CUresult)error, &description);
        return description;
    }
    case cudaErrorUnknown: return "the NVK backend reported an unknown error";
    default: return "unrecognized error code";
    }
}
